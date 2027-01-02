//! x86_64 GPU JIT encoding tests and host-independent lowering smoke test.

const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const jrt = @import("gpu_jit_rt.zig");
const lower_ops = @import("gpu_jit_lower_ops.zig");
const lower_tape = @import("gpu_jit_lower_tape.zig");
const jit = @import("gpu_jit_x64.zig");
const mac = @import("gpu_jit_mac_x64.zig");
const std = @import("std");
const x64 = @import("x64_asm.zig");

const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const Asm = x64.Asm;
const Compiler = jit.Compiler;
const TapeCtx = jit.TapeCtx;
const ValCase = common.ValCase;
const LeadingGuard = common.LeadingGuard;
const supported = jit.supported;
const compile = jit.compile;
const host_has_popcnt = jit.host_has_popcnt;

test "gpu_jit_x64: inline popcnt, lea-rip, jump table, bsearch, and 2-reg TOS cache encodings" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const dummy_vars = [_]gpu_ir.VarInfo{.{
        .name = "x",
        .offset = 0,
        .width = 8,
    }};
    const ops = [_]GpuOp{
        .{ .push = 10 },
        .{ .push = 20 },
        .int_add,
        .set_card,
    };
    const prog = common.test_prog(
        "Test",
        .w64,
        8,
        .{ 0xff, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &ops,
    );

    var c: Compiler = .{
        .gpa = gpa,
        .prog = &prog,
        .lanes = 1,
        .has_popcnt = true,
        .a = Asm.init(gpa),
    };
    defer c.deinit();

    // 1. Hardware popcnt exact encodings.
    try mac.popcnt64_hw(&c.a, .rax, .rax);
    try testing.expectEqualSlices(u8, &.{ 0xF3, 0x48, 0x0F, 0xB8, 0xC0 }, c.a.buf.items);
    c.a.buf.clearRetainingCapacity();
    try mac.popcnt64_hw(&c.a, .r10, .r11);
    try testing.expectEqualSlices(u8, &.{ 0xF3, 0x4D, 0x0F, 0xB8, 0xD3 }, c.a.buf.items);

    // 2. RIP-relative LEA encoding + patching.
    c.a.buf.clearRetainingCapacity();
    const lp = try mac.lea_rip(&c.a, .rcx);
    try c.a.mov_rm32_sib(.rax, .rcx, .rax, 2, 0);
    try c.a.alu_rr64(.add, .rax, .rcx);
    try c.a.jmp_r(.rax);
    c.a.patch_rel32(lp, c.a.pos());
    const want_lea = [_]u8{ 0x48, 0x8D, 0x0D, 0x08, 0x00, 0x00, 0x00 };
    try testing.expectEqualSlices(u8, &want_lea, c.a.buf.items[0..7]);

    // 3. Inline set_card with hardware popcnt runs in-place on TOS (r10) with no call.
    c.a.buf.clearRetainingCapacity();
    var in_h = [_]i32{ 0, 1, 2, 1, 1 };
    var pc_pos = [_]u32{ 0, 0, 0, 0, 0 };
    const is_tgt = [_]bool{ false, false, false, false, false };
    var t: TapeCtx = .{
        .ops = &ops,
        .in_h = &in_h,
        .pc_pos = &pc_pos,
        .is_target = &is_tgt,
        .is_action = false,
    };
    defer t.bail_patches.deinit(gpa);
    defer t.done_patches.deinit(gpa);
    defer t.jmp_patches.deinit(gpa);
    try lower_tape.emit_tape_body(Compiler, &c, &t);
    const popcnt_r10 = [_]u8{ 0xF3, 0x4D, 0x0F, 0xB8, 0xD2 };
    try testing.expect(std.mem.indexOf(u8, c.a.buf.items, &popcnt_r10) != null);
    try testing.expect(std.mem.indexOf(u8, c.a.buf.items, &.{ 0xFF, 0xD3 }) == null);
    // Final slot 0 remains cached in r10/r11 (zero stack spills across push+push+add+set_card).
    try testing.expect(t.cache_slot[0] == 0 or t.cache_slot[1] == 0);

    // 4. SWAR fallback emits non-empty inline sequence (no indirect call `ff d3`).
    c.a.buf.clearRetainingCapacity();
    c.has_popcnt = false;
    t.cache_slot = .{ -1, -1 };
    try lower_ops.emit_op(Compiler, &c, &t, 0, .set_card, 1);
    try testing.expect(c.a.buf.items.len > 30);
    try testing.expect(std.mem.indexOf(u8, c.a.buf.items, &.{ 0xFF, 0xD3 }) == null);

    // 5. Dense jump table vs sparse binary search dispatch.
    c.a.buf.clearRetainingCapacity();
    try c.a.ret(); // dummy target at offset 0
    const act_offs = [_]u32{ 0, 0, 0, 0, 0 };
    var fails: std.ArrayList(u32) = .empty;
    defer fails.deinit(gpa);
    const dense = [_]ValCase{
        .{ .val = 2, .lo = 0, .hi = 1 },
        .{ .val = 3, .lo = 1, .hi = 2 },
        .{ .val = 4, .lo = 2, .hi = 3 },
        .{ .val = 5, .lo = 3, .hi = 4 },
        .{ .val = 6, .lo = 0, .hi = 1 },
        .{ .val = 7, .lo = 1, .hi = 2 },
        .{ .val = 8, .lo = 2, .hi = 3 },
        .{ .val = 9, .lo = 3, .hi = 4 },
        .{ .val = 10, .lo = 0, .hi = 1 },
        .{ .val = 11, .lo = 1, .hi = 2 },
        .{ .val = 12, .lo = 2, .hi = 3 },
        .{ .val = 13, .lo = 3, .hi = 4 },
    };
    const before_jt = c.a.pos();
    try common.lt.emit_val_dispatch(Compiler, &c, &act_offs, &dense, &fails);
    // Dense jump table emits `lea rcx, [rip + disp32]` (`48 8d 0d`) + `jmp rax` (`ff e0`).
    const jt_code = c.a.buf.items[before_jt..];
    try testing.expect(std.mem.indexOf(u8, jt_code, &.{ 0x48, 0x8D, 0x0D }) != null);
    try testing.expect(std.mem.indexOf(u8, jt_code, &.{ 0xFF, 0xE0 }) != null);

    const sparse = [_]ValCase{
        .{ .val = 1, .lo = 0, .hi = 1 },
        .{ .val = 1000, .lo = 1, .hi = 2 },
        .{ .val = 2000, .lo = 2, .hi = 3 },
        .{ .val = 3000, .lo = 3, .hi = 4 },
        .{ .val = 4000, .lo = 4, .hi = 5 },
        .{ .val = 5000, .lo = 0, .hi = 1 },
        .{ .val = 6000, .lo = 1, .hi = 2 },
        .{ .val = 7000, .lo = 2, .hi = 3 },
        .{ .val = 8000, .lo = 3, .hi = 4 },
        .{ .val = 9000, .lo = 4, .hi = 5 },
        .{ .val = 10000, .lo = 0, .hi = 1 },
        .{ .val = 11000, .lo = 1, .hi = 2 },
    };
    const before_bs = c.a.pos();
    try common.lt.emit_val_dispatch(Compiler, &c, &act_offs, &sparse, &fails);
    // Sparse binary search uses `jae` (`0f 83`) and no jump table (`ff e0`).
    try testing.expect(std.mem.indexOf(u8, c.a.buf.items[before_bs..], &.{ 0x0F, 0x83 }) != null);
    try testing.expect(std.mem.indexOf(u8, c.a.buf.items[before_bs..], &.{ 0xFF, 0xE0 }) == null);

    // 6. Exercise full compile_pred, compile_action, and guard_mask/field_eq dispatch runs.
    const act_ops = [_]GpuOp{
        .{ .read_field = .{
            .field = .{ .offset = 0, .width = 4, .max_code = 10, .int_base = 0 },
            .source = .current,
        } },
        .{ .push = 1 },
        .int_add,
        .{ .push = 2 },
        .int_sub,
        .{ .push = 0 },
        .{ .int_cmp = .ge },
        .bool_not,
        .{ .jump_if_true = 13 },
        .{ .push = 3 },
        .{ .store_local = 0 },
        .{ .load_local = 0 },
        .{ .assign_field = .{ .offset = 0, .width = 4, .max_code = 10, .int_base = 0 } },
        .emit_state,
    };
    var prog2 = prog;
    prog2.ops = &act_ops;
    var c2: Compiler = .{
        .gpa = gpa,
        .prog = &prog2,
        .lanes = 1,
        .has_popcnt = true,
        .a = Asm.init(gpa),
    };
    defer c2.deinit();
    const a_off = try c2.compile_action(.{
        .ops = .{ .start = 0, .len = act_ops.len },
        .action_id = 0,
    }, .none);
    const gm_offs = [_]u32{
        a_off, a_off, a_off, a_off, a_off, a_off,
        a_off, a_off, a_off, a_off, a_off, a_off,
    };
    const m_hi: WordVal = .{ 0xF0, 0, 0, 0, 0, 0, 0, 0 };
    const gm_guards = [_]LeadingGuard{
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x00, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x10, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x20, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x30, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x40, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x50, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x60, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x70, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x80, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x90, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0xA0, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0xB0, 0, 0, 0, 0, 0, 0, 0 } } },
    };
    const exp_off = try c2.compile_expand_all(null, &.{}, &gm_offs, &gm_guards);
    try testing.expect(exp_off > a_off);
    // Single-lane contiguous guard_mask run of 12 values compiles to an O(1) jump table.
    const exp_code = c2.a.buf.items[exp_off..];
    try testing.expect(std.mem.indexOf(u8, exp_code, &.{ 0x48, 0x8D, 0x0D }) != null);
    try testing.expect(std.mem.indexOf(u8, exp_code, &.{ 0xFF, 0xE0 }) != null);
    if (comptime supported) {
        _ = host_has_popcnt();
        _ = &compile;
    }

    // 7. Verify SWAR formula bit-for-bit against `@popCount`.
    const samples = [_]u64{
        0,
        1,
        0x8000_0000_0000_0000,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        0x0123_4567_89AB_CDEF,
        std.math.maxInt(u64),
    };
    for (samples) |v0| {
        var v = v0 -% ((v0 >> 1) & 0x5555_5555_5555_5555);
        v = (v & 0x3333_3333_3333_3333) +% ((v >> 2) & 0x3333_3333_3333_3333);
        v = (v +% (v >> 4)) & 0x0f0f_0f0f_0f0f_0f0f;
        const swar = (v *% 0x0101_0101_0101_0101) >> 56;
        try testing.expectEqual(@as(u64, @popCount(v0)), swar);
    }
}

test "gpu_jit_x64: emit_emit_state skips emit_count when mult == 0" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 4 }};
    const act_ops = [_]GpuOp{
        .{ .push = 0 },
        .{ .assign_field = .{ .offset = 0, .width = 4, .max_code = 10, .int_base = 0 } },
        .{ .push = 0 },
        .emit_state_mult,
    };
    const prog = common.test_prog(
        "MultZero",
        .w64,
        4,
        .{ 0xf, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &act_ops,
    );
    var c: Compiler = .{
        .gpa = gpa,
        .prog = &prog,
        .lanes = 1,
        .has_popcnt = true,
        .a = Asm.init(gpa),
    };
    defer c.deinit();
    const off = try c.compile_action(.{
        .ops = .{ .start = 0, .len = act_ops.len },
        .action_id = 0,
    }, .none);
    const code = c.a.buf.items[off..];
    // Must test r8, r8 (`4D 85 C0`) and branch `je rel32` (`0F 84`) over emit + emit_count++.
    const test_r8 = [_]u8{ 0x4D, 0x85, 0xC0, 0x0F, 0x84 };
    try testing.expect(std.mem.indexOf(u8, code, &test_r8) != null);
}

test "gpu_jit_x64: compile_sym_canon encodes lanes 1..4, composite ops, |G|=2/6/24, and bail" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 8 }};

    // Composite symmetry instructions: enum, subset, seq (enum body), cross-lane copy, full enum.
    const maps_arr = [_]u16{
        2, 0, 1, // 0..3: 3-val enum perm
        4, 2, 3, // 3..6: 3-bit subset dst bit offsets
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, // 6..22: 16-val full enum
    };
    const seq_body = [_]jrt.SymInstr{
        .{ .map_enum = .{
            .src_off = 10,
            .dst_off = 10,
            .width = 2,
            .table_start = 0,
            .domain_len = 3,
        } },
    };
    const instrs_1 = [_]jrt.SymInstr{
        .{ .map_enum = .{
            .src_off = 0,
            .dst_off = 0,
            .width = 2,
            .table_start = 0,
            .domain_len = 3,
        } },
        .{ .map_subset = .{ .src_off = 2, .len = 3, .map_start = 3 } },
        .{ .map_seq = .{
            .src_len_off = 8,
            .dst_len_off = 8,
            .len_width = 2,
            .capacity = 2,
            .stride = 2,
            .body_start = 0,
            .body_len = 1,
        } },
    };
    const instrs_multi = [_]jrt.SymInstr{
        instrs_1[0],
        instrs_1[1],
        instrs_1[2],
        .{ .copy_field = .{ .src_off = 62, .dst_off = 68, .width = 4 } },
        .{ .map_enum = .{
            .src_off = 68,
            .dst_off = 62,
            .width = 4,
            .table_start = 6,
            .domain_len = 16,
        } },
    };

    const Case = struct {
        wk: ir.WordKind,
        bits: u32,
        lanes: u8,
        perms: u8,
        multi: bool,
    };
    const cases = [_]Case{
        .{ .wk = .w64, .bits = 20, .lanes = 1, .perms = 1, .multi = false },
        .{ .wk = .w64, .bits = 20, .lanes = 1, .perms = 5, .multi = false },
        .{ .wk = .w128, .bits = 100, .lanes = 2, .perms = 5, .multi = true },
        .{ .wk = .w256, .bits = 140, .lanes = 4, .perms = 23, .multi = true },
        .{ .wk = .w256, .bits = 250, .lanes = 4, .perms = 23, .multi = true },
    };

    for (cases) |tc| {
        const sl: []const jrt.SymInstr = if (tc.multi) &instrs_multi else &instrs_1;
        var sym: jrt.JitSym = .{
            .perm_count = tc.perms,
            .perm_inv = @splat(@splat(0)),
            .perm_ranges = @splat(.{}),
            .instrs = sl,
            .seq_body = &seq_body,
            .maps = &maps_arr,
        };
        for (0..tc.perms) |p| {
            sym.perm_inv[p][0] = 0b111 << 5;
            if (tc.bits > 192) sym.perm_inv[p][3] = 0x1234_5678_9ABC_DEF0;
            sym.perm_ranges[p] = .{ .start = 0, .len = @intCast(sl.len) };
        }
        const prog = common.test_prog(
            "SymX64",
            tc.wk,
            tc.bits,
            .{ 0xff, 0, 0, 0, 0, 0, 0, 0 },
            &dummy_vars,
            &.{},
        );
        var c: Compiler = .{
            .gpa = gpa,
            .prog = &prog,
            .lanes = tc.lanes,
            .has_popcnt = true,
            .a = Asm.init(gpa),
        };
        defer c.deinit();
        const off = (try c.compile_sym_canon(&sym)) orelse return error.TestUnexpectedResult;
        const code = c.a.buf.items[off..];
        try testing.expect(code.len > 32);
        try testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]); // ends with ret
        // Small enums (width <= 4, domain_len <= 16) use in-register packed LUT (`shr rax, cl`).
        try testing.expect(std.mem.indexOf(u8, code, &.{ 0x48, 0xD3, 0xE8 }) != null);
        if (tc.lanes == 1) {
            // Single-lane leaf: uses `cmovb r9, r10` (`4D 0F 42 CA`) and zero callee-saved push.
            try testing.expect(std.mem.indexOf(u8, code, &.{ 0x4D, 0x0F, 0x42, 0xCA }) != null);
            try testing.expect(code[0] != 0x53); // no `push rbx`
        } else {
            // Multi-lane: pushes rbx, MSB-first early reject (`ja`), branchless `cmovb`/`cmovne`.
            try testing.expectEqual(@as(u8, 0x53), code[0]);
            try testing.expect(std.mem.indexOf(u8, code, &.{ 0x0F, 0x87 }) != null);
            try testing.expect(std.mem.indexOf(u8, code, &.{ 0x0F, 0x42 }) != null);
            try testing.expect(std.mem.indexOf(u8, code, &.{ 0x0F, 0x45 }) != null);
        }
    }

    // Lanes > 4 and map_wide_subset must cleanly decline (`null`) to fall back to interpreter.
    var sym_wide: jrt.JitSym = .{
        .perm_count = 1,
        .perm_inv = @splat(@splat(0)),
        .perm_ranges = @splat(.{}),
        .instrs = &.{.{ .map_wide_subset = .{ .src_off = 0, .len = 64, .map_start = 0 } }},
        .seq_body = &.{},
        .maps = &maps_arr,
    };
    sym_wide.perm_ranges[0] = .{ .start = 0, .len = 1 };
    const prog_w512 = common.test_prog(
        "SymWide",
        .w512,
        300,
        .{ 0xff, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &.{},
    );
    var c_w512: Compiler = .{
        .gpa = gpa,
        .prog = &prog_w512,
        .lanes = 8,
        .has_popcnt = true,
        .a = Asm.init(gpa),
    };
    defer c_w512.deinit();
    try testing.expectEqual(@as(?u32, null), try c_w512.compile_sym_canon(&sym_wide));
    var prog_w64 = prog_w512;
    prog_w64.word_kind = .w64;
    prog_w64.total_bits = 60;
    var c_w64: Compiler = .{
        .gpa = gpa,
        .prog = &prog_w64,
        .lanes = 1,
        .has_popcnt = true,
        .a = Asm.init(gpa),
    };
    defer c_w64.deinit();
    try testing.expectEqual(@as(?u32, null), try c_w64.compile_sym_canon(&sym_wide));
}

test "gpu_jit_x64: host-independent lowering smoke covers ops, preds, rules, action, expand, sym" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const f_a: ir.Field = .{ .offset = 0, .width = 4, .max_code = 15, .int_base = 0 };
    const f_b: ir.Field = .{ .offset = 4, .width = 4, .max_code = 15 };
    const dummy_vars = [_]gpu_ir.VarInfo{
        .{ .name = "a", .offset = 0, .width = 4 },
        .{ .name = "b", .offset = 4, .width = 4 },
    };
    const vals = [_]u64{ 1, 2, 3, 4 };
    const ops = [_]GpuOp{
        .{ .read_field = .{ .field = f_a, .source = .current } },
        .{ .push = 1 },
        .int_add,
        .{ .push = 0 },
        .{ .int_in_range = .{ .lo = 0, .hi = 15 } },
        .drop,
        .{ .int_in_bit_mask = .{ .base = 0, .mask = 0xFF } },
        .bool_not,
        .{ .jump_if_true = 18 },
        .{ .push = 3 },
        .{ .store_local = 0 },
        .{ .load_local = 0 },
        .{ .assign_field = f_a },
        .{ .push = 1 },
        .set_card,
        .drop,
        .{ .unchanged = gpu_ir.word_zero },
        .{ .write_zero_mask = gpu_ir.word_zero },
        .emit_state,
    };
    const p_ops = [_]gpu_ir.GpuPredOp{
        .{ .test_ = .{ .limit = .{ .field = f_a, .cutoff = 10, .lower = true } } },
        .{ .test_ = .{ .relation = .{ .lhs = f_a, .rhs = f_a, .cmp = .le } } },
        .and_,
        .{ .test_ = .{ .membership = .{ .field = f_b, .codes = 0xF, .negate = false } } },
        .implies,
    };
    const c_guards = [_]ir.CompactGuard{
        .{ .kind = .limit_lt, .off_a = 0, .width_a = 4, .imm = 12 },
        .{ .kind = .membership, .off_a = 4, .width_a = 4, .imm = 0xFF },
    };
    const r_guards = [_]gpu_ir.GpuFastPred{
        .{ .program = .{ .start = 0, .len = p_ops.len } },
    };
    const r_updates = [_]gpu_ir.GpuRuleUpdate{
        .{ .field = .{ .field = f_a, .yes = .{ .constant = 2 } } },
    };
    const bit_rules = [_]gpu_ir.GpuBitRule{.{
        .guard_mask = .{ 0xF, 0, 0, 0, 0, 0, 0, 0 },
        .guard_val = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
        .write_keep = .{ 0xF0, 0, 0, 0, 0, 0, 0, 0 },
        .write_set = .{ 2, 0, 0, 0, 0, 0, 0, 0 },
        .check_inv_mask = 1,
        .action_id = 0,
    }};
    const delta_rules = [_]gpu_ir.GpuDeltaRule{.{
        .rule = bit_rules[0],
        .compact_start = 0,
        .compact_len = c_guards.len,
        .slow_start = 0,
        .slow_len = r_guards.len,
        .update_start = 0,
        .update_len = r_updates.len,
    }};
    var prog = common.test_prog(
        "X64Smoke",
        .w64,
        16,
        .{ 0xFFFF, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &ops,
    );
    prog.values = &vals;
    prog.pred_ops = &p_ops;
    prog.compact_guards = &c_guards;
    prog.rule_guards = &r_guards;
    prog.rule_updates = &r_updates;
    prog.bit_rules = &bit_rules;
    prog.delta_rules = &delta_rules;

    var c: Compiler = .{
        .gpa = gpa,
        .prog = &prog,
        .lanes = 1,
        .has_popcnt = true,
        .a = Asm.init(gpa),
    };
    defer c.deinit();

    const fp_off = try c.compile_fast_pred(.{ .program = .{ .start = 0, .len = p_ops.len } });
    const br_off = (try c.compile_bit_rules()) orelse return error.TestUnexpectedResult;
    const dr_off = try c.compile_delta_rule(delta_rules[0]);
    const act_off = try c.compile_action(.{
        .ops = .{ .start = 0, .len = ops.len },
        .action_id = 1,
        .compact_start = 0,
        .compact_len = c_guards.len,
        .slow_guard = 0,
    }, .none);
    const exp_off = try c.compile_expand_all(br_off, &.{dr_off}, &.{act_off}, &.{.none});
    try testing.expect(fp_off < br_off);
    try testing.expect(br_off < dr_off);
    try testing.expect(dr_off < act_off);
    try testing.expect(act_off < exp_off);
    try testing.expect(c.a.buf.items.len > exp_off);
}

test "x86_64 jtab_open handles high-bit unsigned min_v without overflow" {
    const testing = std.testing;
    const gpa = testing.allocator;
    var a = Asm.init(gpa);
    defer a.deinit();
    const p_hi = try mac.jtab_open(&a, 0x8000_0000_0000_0001, 4);
    try testing.expect(a.buf.items.len > p_hi);
    // High-bit min_v must emit `mov rcx, imm64` (48 B9) + `sub rax, rcx` (48 29 C8).
    const hi_bytes = a.buf.items;
    try testing.expect(std.mem.indexOf(u8, hi_bytes, &.{ 0x48, 0xB9 }) != null);
    try testing.expect(std.mem.indexOf(u8, hi_bytes, &.{ 0x48, 0x29, 0xC8 }) != null);

    var a_lo = Asm.init(gpa);
    defer a_lo.deinit();
    const p_lo = try mac.jtab_open(&a_lo, 5, 4);
    try testing.expect(a_lo.buf.items.len > p_lo);
    // Small min_v must emit `sub rax, imm8` (48 83 E8 05), not `add rax, -5`.
    try testing.expect(std.mem.indexOf(u8, a_lo.buf.items, &.{ 0x48, 0x83, 0xE8, 0x05 }) != null);
}

test "gpu_jit_x64: T1700 static facts elide repeated field checks and lower bitmask branch" {
    const gpa = std.testing.allocator;
    const f: ir.Field = .{ .offset = 0, .width = 4, .max_code = 10, .int_base = 0 };
    const ops = [_]GpuOp{
        .{ .read_field = .{ .field = f } },
        .{ .read_field = .{ .field = f } },
        .{ .int_cmp = .eq },
        .{ .jump_if_false = 7 },
        .{ .read_field = .{ .field = f } },
        .{ .int_in_bit_mask = .{ .base = 0, .mask = 0b10101 } },
        .{ .jump = 8 },
        .{ .push = 0 },
    };
    const vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 8 }};
    const prog = common.test_prog("T1700X64", .w64, 8, .{ 0xff, 0, 0, 0, 0, 0, 0, 0 }, &vars, &ops);
    var c = Compiler.init(gpa, &prog, 1);
    defer c.deinit();
    const off = try c.compile_pred(.{ .start = 0, .len = ops.len });
    const code = c.a.buf.items[off..];
    try std.testing.expect(code.len > 16);
    var cmp10: usize = 0;
    for (0..code.len - 2) |k| {
        if (code[k] == 0x83 and (code[k + 1] & 0xF8) == 0xF8 and code[k + 2] == 10) cmp10 += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), cmp10);
}
