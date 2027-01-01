//! Host-independent lowering tests driving the real x64 `JitCompiler` on any host (including macOS
//! arm64), exercising every unified `jit_lower_*` family and verifying its emitted bytes and
//! fusion bookkeeping.
const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const jit_x64 = @import("jit_x64.zig");
const lc = @import("jit_lower_cold.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const x64 = @import("x64_asm.zig");

const ValueId = value.ValueId;
const PackedSchema = packed_row.PackedSchema;
const PackedCode = general_ir.PackedCode;
const CompiledModel = general_ir.CompiledModel;
const Inst = general_ir.Inst;
const Op = general_ir.Op;
const UnitSpan = @import("jit_common.zig").UnitSpan;
const JitCompiler = jit_x64.JitCompiler;

/// Constants: 0 false, 1 true, 2 small 0, 3 small 5, 4 perm 5000, 5 str, 6 model, 7 (), 8 {}.
const Env = struct {
    strings: intern.StringPool,
    pool: value.ValuePool,
    consts: [9]ValueId,
    fields: [1]value.StrId,
    defs: [4]general_ir.CompiledDef,
    model: CompiledModel,

    fn init(env: *Env, gpa: std.mem.Allocator) !void {
        try intern.StringPool.init_in_place(&env.strings, gpa);
        errdefer env.strings.deinit(gpa);
        try value.ValuePool.init_in_place(&env.pool, gpa, &env.strings);
        errdefer env.pool.deinit();
        const s = try env.strings.intern(gpa, "s");
        const p = &env.pool;
        env.consts = .{
            p.mk_bool(false),             p.mk_bool(true),
            try p.mk_int(0),              try p.mk_int(5),
            try p.mk_int_in(.perm, 5000), try p.mk_str(s),
            try p.mk_model(s),            try p.mk_tuple(&.{}),
            try p.mk_set(&.{}),
        };
        env.fields = .{s};
        const pure: general_ir.CompiledDef = .{ .is_pure = true };
        env.defs = .{ pure, .{}, .{ .arity = 1, .is_pure = true }, .{ .arity = 1 } };
        env.model = .{ .consts = &env.consts, .field_names = &env.fields, .rec_defs = &env.defs };
        assert(env.model.consts.len == 9);
        assert(env.model.field_names.len == 1);
        assert(env.model.rec_defs.len == 4);
    }

    fn deinit(env: *Env, gpa: std.mem.Allocator) void {
        assert(env.model.consts.len >= 9);
        assert(env.model.field_names.len == 1);
        env.pool.deinit();
        env.strings.deinit(gpa);
    }
};

/// Parses `op [a [b [flags]]]` statements separated by `;` or newlines into `buf`.
fn prog(buf: []Inst, text: []const u8) []Inst {
    assert(buf.len > 0);
    assert(text.len > 0);
    var n: usize = 0;
    var stmts = std.mem.tokenizeAny(u8, text, ";\n");
    while (stmts.next()) |stmt| : (n += 1) {
        var f = std.mem.tokenizeScalar(u8, stmt, ' ');
        var inst: Inst = .{ .op = std.meta.stringToEnum(Op, f.next().?).? };
        if (f.next()) |t| inst.a = std.fmt.parseInt(u16, t, 10) catch unreachable;
        if (f.next()) |t| inst.b = std.fmt.parseInt(u16, t, 10) catch unreachable;
        if (f.next()) |t| inst.flags = std.fmt.parseInt(u8, t, 10) catch unreachable;
        buf[n] = inst;
    }
    assert(n > 0);
    assert(n <= buf.len);
    return buf[0..n];
}

fn emit_case(env: *Env, code: []const Inst, fused: ?[]const u32) !usize {
    assert(code.len > 0);
    assert(env.model.consts.len >= 9);
    return emit_case_full(env, null, null, code, fused);
}

fn emit_case_full(
    env: *Env,
    pcode: ?*const PackedCode,
    schema: ?*const PackedSchema,
    code: []const Inst,
    fused: ?[]const u32,
) !usize {
    assert(code.len > 0);
    assert(env.model.consts.len >= 9);
    const gpa = std.testing.allocator;
    const units = [_]UnitSpan{.{ .entry = 0, .len = @intCast(code.len) }};
    const pc_to_off = try gpa.alloc(u32, code.len);
    defer gpa.free(pc_to_off);
    @memset(pc_to_off, rt.invalid_pc);
    var comp: JitCompiler = .{
        .gpa = gpa,
        .model = &env.model,
        .pool = &env.pool,
        .pcode = pcode,
        .schema = schema,
        .code = code,
        .a = x64.Asm.init(gpa),
        .pc_to_off = pc_to_off,
    };
    defer comp.deinit();
    try lc.Emitter(JitCompiler).run(&comp, &units);
    for (pc_to_off, 0..) |off, pc| {
        const skip = fused orelse continue;
        const is_fused = std.mem.indexOfScalar(u32, skip, @intCast(pc)) != null;
        try std.testing.expectEqual(is_fused, off == rt.invalid_pc);
    }
    try std.testing.expect(comp.a.buf.items.len > 0);
    return comp.a.buf.items.len;
}

const TestSchema = struct {
    rec_val: ValueId,
    consts_ext: [10]ValueId,
    rshapes: [1]packed_row.RecShape,
    rslots: [2]packed_row.RecBitSlot,
    rvals: [1]ValueId,
    p2b: [1]u16,
    univ_elems: [2]ValueId,
    univs: [1]packed_row.BitsetUniv,
    perm_keys_small: [2]ValueId,
    perm_keys_big: [10]ValueId,
    nodes: [8]packed_row.ShapeNode,
    sc: PackedSchema,
    bs_masks: [4]u32,
    bs_descs: [2]general_ir.BitsetLoopDesc,
    t_slots: [1]general_ir.PackedTypeSlot,
    t_checks: [1]general_ir.PackedTypeCheck,
    pc: PackedCode,

    fn init_nodes(ts: *TestSchema, env: *Env) void {
        assert(env.model.consts.len >= 9);
        assert(env.consts[2] != env.consts[3]);
        ts.perm_keys_small = .{ env.consts[2], env.consts[3] };
        ts.perm_keys_big = @splat(env.consts[2]);
        ts.nodes = .{
            .{ .kind = .fixed_record, .dom_kind = .rec_fields, .len = 1, .child_node = 1 },
            .{ .kind = .leaf, .len = 1, .slot_count = 1 },
            .{ .kind = .bitset_set, .len = 1, .slot_offset = 1, .slot_count = 1, .key_start = 0 },
            .{ .kind = .fixed_fcn, .dom_kind = .int_range, .len = 1, .child_node = 0, .int_lo = 0 },
            .{
                .kind = .fixed_fcn,
                .dom_kind = .perm_keys,
                .len = 2,
                .uniform = true,
                .child_node = 1,
                .key_start = 0,
                .slot_count = 2,
            },
            .{
                .kind = .fixed_fcn,
                .dom_kind = .perm_keys,
                .len = 10,
                .uniform = true,
                .child_node = 1,
                .key_start = 0,
                .slot_count = 10,
            },
            .{ .kind = .leaf, .len = 1, .slot_count = 1 },
            .{
                .kind = .bitset_set,
                .len = 2,
                .slot_offset = 17,
                .slot_count = 2,
                .key_start = 0,
            },
        };
    }

    fn init_vars(ts: *TestSchema, env: *Env) void {
        assert(env.fields.len == 1);
        assert(ts.nodes[0].kind == .fixed_record);
        ts.sc = .{
            .active = true,
            .n_vars = 7,
            .total_slots = 19,
            .nodes = &ts.nodes,
            .field_names = &env.fields,
            .dom_keys = &ts.perm_keys_big,
            .bitset_univs = &ts.univs,
        };
        const roots = [_]u16{ 0, 2, 3, 4, 5, 6, 7 };
        const starts = [_]u16{ 0, 1, 2, 3, 5, 15, 17 };
        const counts = [_]u16{ 1, 1, 1, 2, 10, 1, 2 };
        for (roots, starts, counts, 0..) |r, st, cnt, i| {
            ts.sc.var_roots[i] = r;
            ts.sc.var_slot_start[i] = st;
            ts.sc.var_slot_count[i] = cnt;
        }
        ts.bs_masks = .{ 1, 0, 3, 0 };
        ts.bs_descs = .{
            .{ .vi = 1, .mask_off = 0, .is_nxt = false },
            .{ .vi = 6, .mask_off = general_ir.invalid_u16, .is_nxt = true },
        };
        ts.t_slots = .{.{ .rel_slot = 0, .set_idx = 0 }};
        ts.t_checks = .{.{ .var_idx = 3, .slot_start = 0, .slot_len = 1, .child_stride = 1 }};
        ts.pc = .{
            .bitset_masks = &ts.bs_masks,
            .bitset_descs = &ts.bs_descs,
            .type_slots = &ts.t_slots,
            .type_checks = &ts.t_checks,
        };
        assert(ts.sc.var_slot_start[6] + ts.sc.var_slot_count[6] == ts.sc.total_slots);
    }

    fn init(ts: *TestSchema, env: *Env) !void {
        assert(env.fields.len == 1);
        const s = env.fields[0];
        ts.rec_val = try env.pool.mk_record_sorted(.perm, &.{s}, &.{env.consts[2]});
        @memcpy(ts.consts_ext[0..9], &env.consts);
        ts.consts_ext[9] = ts.rec_val;
        env.model.consts = &ts.consts_ext;

        var shape: packed_row.RecShape = .{ .n_fields = 1 };
        shape.names[0] = s;
        ts.rshapes = .{shape};
        ts.rslots = .{ .{}, .{} };
        ts.rvals = .{env.consts[2]};
        ts.p2b = .{0};
        ts.univ_elems = .{ env.consts[2], env.consts[3] };
        ts.univs = .{.{
            .elems = &ts.univ_elems,
            .perm_to_bit = &ts.p2b,
            .rec_shapes = &ts.rshapes,
            .rec_slots = &ts.rslots,
            .rec_vals = &ts.rvals,
            .rec_mask = 1,
        }};
        ts.init_nodes(env);
        ts.init_vars(env);
        assert(ts.sc.active);
        assert(env.model.consts.len == 10);
    }
};

test "x64 lowering emits fused eq and eq_const branches on every host" {
    var env: Env = undefined;
    try env.init(std.testing.allocator);
    defer env.deinit(std.testing.allocator);
    var buf: [16]Inst = undefined;
    const code = prog(&buf,
        \\load_cur_var 0; load_const 2; eq; jmp_false 8; load_cur_var 0; load_cur_var 1
        \\eq; jmp_false 8; ret_bool
    );
    _ = try emit_case(&env, code, &.{ 2, 3, 7 });
}

test "x64 lowering emits arithmetic, equality, control flow and stack ops" {
    var env: Env = undefined;
    try env.init(std.testing.allocator);
    defer env.deinit(std.testing.allocator);
    var buf: [32]Inst = undefined;
    const arith = prog(&buf, "load_local 0; load_local 1; add; neg; pop; ret_val");
    for ([_]Op{ .add, .sub, .mul, .lt, .le, .gt, .ge, .eq, .ne, .eqv }) |op| {
        arith[2].op = op;
        _ = try emit_case(&env, arith, &.{});
    }
    arith[2] = .{ .op = .eq, .flags = 1 };
    _ = try emit_case(&env, arith, &.{});
    const control = prog(&buf,
        \\load_local 0; jmp_false 8; load_local 0; jmp_true 8; load_local 0; jmp_false_keep 8
        \\load_local 0; jmp_true_keep 0; load_local 0; imp_check 13; load_local 0; guard_check
        \\load_local 0; to_bool; not_op; load_local 0; jmp 18; pop; load_local 0; ret_bool
        \\load_local 0; ret_val; case_fail; fallback_ast
    );
    _ = try emit_case(&env, control, &.{});
    const stack = prog(&buf,
        \\load_const 3; load_local 1; store_local 2; store_local 3; store_local 4
        \\clear_locals 0 3; load_local 0; dup; pop; pop; load_packed_const 0
        \\jmp_if_cached 1 12; jmp_if_cached 1 40; ret_val
    );
    _ = try emit_case(&env, stack, &.{});
}

test "x64 lowering fuses add/sub const, compare and eq branches" {
    var env: Env = undefined;
    try env.init(std.testing.allocator);
    defer env.deinit(std.testing.allocator);
    var buf: [8]Inst = undefined;
    const addsub = prog(&buf,
        \\load_local 0; load_const 3; add; load_const 3; sub; load_const 2; add; ret_val
    );
    _ = try emit_case(&env, addsub, &.{ 2, 4, 6 });
    const code = prog(&buf, "load_local 0; load_const 3; lt; jmp_true 4; load_local 0; ret_bool");
    const brs = [_]Op{ .jmp_false, .jmp_true, .guard_check };
    for ([_]Op{ .lt, .le, .gt, .ge, .eq, .ne }) |c| for (brs) |b| {
        code[2].op = c;
        code[3].op = b;
        const is_eq = c == .eq or c == .ne;
        for ([_]u16{ 0, 1, 2, 3, 5, 6, 7 }) |k| {
            code[1].a = k;
            const small = k >= 2 and k <= 3;
            if (!is_eq and !small) continue;
            _ = try emit_case(&env, code, &.{ 2, 3 });
        }
        for ([_]u16{ 4, 8 }) |k| {
            code[1].a = k;
            if (is_eq) _ = try emit_case(&env, code, null);
        }
        code[1] = .{ .op = .load_local, .a = 1 };
        _ = try emit_case(&env, code, &.{3});
        code[1] = .{ .op = .load_const, .a = 3 };
    };
}

test "x64 lowering emits records, applications, builtins, sets and definition calls" {
    var env: Env = undefined;
    try env.init(std.testing.allocator);
    defer env.deinit(std.testing.allocator);
    var buf: [32]Inst = undefined;
    const code = prog(&buf,
        \\load_local 0; field_access 0; fcn_apply 1; fcn_apply 2; fcn_apply 3; div_floor; mod_op
        \\set_cup 0 0 0; set_diff 0 0 2; set_cap; powerset; in_domain; mk_tuple 3; mk_tuple 2
        \\load_local 1; in_set; mk_tuple 2; pop; call_builtin 0 2; call_builtin 0 1; ret_val
    );
    for ([_]stdlib.Fn{ .len, .head, .cardinality }) |f| {
        code[19] = .{ .op = .call_builtin, .a = @backingInt(f), .b = 1 };
        _ = try emit_case(&env, code, null);
    }
    const calls = prog(&buf,
        \\call_def 0; call_def 1; call_def 2; call_def 3; call_def 0 0 1; call_def 1 0 1
        \\call_def 2 0 1; call_def 9; load_or_call_thunk 1 10; load_or_call_thunk 1 99; ret_thunk
    );
    _ = try emit_case(&env, calls, &.{});
}

test "x64 lowering emits packed rec-bitset, const-assign and ev-const-step fusions" {
    var env: Env = undefined;
    try env.init(std.testing.allocator);
    defer env.deinit(std.testing.allocator);
    var ts: TestSchema = undefined;
    try ts.init(&env);
    const code = [_]Inst{
        .{ .op = .load_const, .a = 9 },
        .{ .op = .assign_nxt, .a = 0, .flags = 0 },
        .{ .op = .load_const, .a = 2 },
        .{ .op = .mk_record, .a = 1, .b = 0 },
        .{ .op = .in_cur_bitset, .a = 1, .flags = 0 },
        .{ .op = .pop },
        .{ .op = .load_const, .a = 2 },
        .{ .op = .mk_record, .a = 1, .b = 0 },
        .{ .op = .assign_nxt_set_add, .a = 1, .flags = 0 },
        .{ .op = .load_const, .a = 2 },
        .{ .op = .load_const, .a = 2 },
        .{ .op = .mk_record, .a = 1, .b = 0 },
        .{ .op = .assign_nxt_set_add, .a = 1, .flags = 4 },
        .{ .op = .load_const, .a = 2 },
        .{ .op = .mk_record, .a = 1, .b = 0 },
        .{ .op = .bitset_nxt_upd, .a = 1, .flags = 2 },
        .{ .op = .except_var_begin, .a = 2, .flags = 0 },
        .{ .op = .load_const, .a = 2 },
        .{ .op = .except_var_step, .a = 0, .c = 0, .flags = 0 },
        .{ .op = .load_const, .a = 5 },
        .{ .op = .except_var_step, .a = 0, .c = 1, .flags = 1 },
        .{ .op = .load_const, .a = 9 },
        .{ .op = .except_var_write, .a = 1, .flags = 0 },
        .{ .op = .ret_val },
    };
    _ = try emit_case_full(&env, null, &ts.sc, &code, &.{ 1, 4, 8, 12, 15, 20, 22 });
}

test "x64 lowering exercises dom, membership and type checks" {
    var env: Env = undefined;
    try env.init(std.testing.allocator);
    defer env.deinit(std.testing.allocator);
    var ts: TestSchema = undefined;
    try ts.init(&env);
    const code = [_]Inst{
        .{ .op = .eq_cur_bitset_const, .a = 1, .b = 0, .flags = 0 },
        .{ .op = .eq_cur_bitset_const, .a = 1, .b = general_ir.invalid_u16, .flags = 1 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .in_cur_bitset, .a = 1, .flags = 0 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .in_cur_bitset, .a = 1, .flags = 3 },
        .{ .op = .check_packed_type, .a = 0, .flags = 0 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .check_packed_type_idx1, .a = 0, .flags = 1 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .in_set },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .not_in_set },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .check_in_set },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .check_set, .flags = 0 },
        .{ .op = .check_set, .flags = 1 },
        .{ .op = .check_set, .flags = 2 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_cur_var_idx1, .a = 4, .flags = 0 },
        .{ .op = .ret_val },
    };
    _ = try emit_case_full(&env, &ts.pc, &ts.sc, &code, &.{});
}

test "x64 lowering exercises except_var, unchanged, assign and emit_action" {
    var env: Env = undefined;
    try env.init(std.testing.allocator);
    defer env.deinit(std.testing.allocator);
    var ts: TestSchema = undefined;
    try ts.init(&env);
    const code = [_]Inst{
        .{ .op = .except_var_begin, .a = 5, .flags = 0 },
        .{ .op = .except_var_end, .a = 5 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .except_var_begin, .a = 3, .flags = 1 },
        .{ .op = .except_var_slot, .a = 0, .b = 0, .c = 0, .flags = 1 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .except_var_write, .a = 1, .flags = 0 },
        .{ .op = .except_var_end, .a = 3 },
        .{ .op = .except_var_begin, .a = 2, .flags = 0 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .except_var_step, .a = 0, .c = 0, .flags = 0 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .except_var_write, .a = 1, .b = 0, .c = 1, .flags = 1 },
        .{ .op = .except_var_end, .a = 2 },
        .{ .op = .unchanged_var, .a = 0 },
        .{ .op = .unchanged_mask, .a = 0x3, .b = 0 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .assign_nxt, .a = 5 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .assign_nxt, .a = 0, .b = 0, .flags = 1 },
        .{ .op = .assign_nxt_set_add, .a = 1, .b = 0, .flags = 1 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .assign_nxt_set_add, .a = 1, .flags = 2 },
        .{ .op = .emit_action },
        .{ .op = .ret_val },
    };
    _ = try emit_case_full(&env, &ts.pc, &ts.sc, &code, &.{});
    const unpacked = [_]Inst{
        .{ .op = .load_local, .a = 0 },
        .{ .op = .assign_nxt, .a = 0 },
        .{ .op = .ret_val },
    };
    _ = try emit_case(&env, &unpacked, &.{});
}

test "x64 lowering exercises choices and loops" {
    var env: Env = undefined;
    try env.init(std.testing.allocator);
    defer env.deinit(std.testing.allocator);
    var ts: TestSchema = undefined;
    try ts.init(&env);
    const code = [_]Inst{
        .{ .op = .choice_disj, .a = 1 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .choice_iter_init, .a = 0, .flags = 0 },
        .{ .op = .choice_iter_bitset, .a = 0, .b = 0, .flags = 0 },
        .{ .op = .choice_iter_bitset, .a = 0, .b = 1, .flags = 0 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .quant_init, .a = 0, .b = 1, .flags = 0 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .quant_next, .a = 9, .b = 7 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .iter_push, .a = 0, .b = 11, .flags = 0x80 },
        .{ .op = .iter_next, .a = 10 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .choose_init, .a = 0, .flags = 0 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .choose_next, .a = 16, .b = 14, .c = 0 },
        .{ .op = .quant_init_bitset, .a = 0, .b = 18, .c = 0, .flags = 1 },
        .{ .op = .iter_push_bitset, .a = 0, .b = 18, .c = 1, .flags = 0 },
        .{ .op = .pair_quant_init, .a = 0, .b = 19, .flags = 1 },
        .{ .op = .ret_val },
    };
    _ = try emit_case_full(&env, &ts.pc, &ts.sc, &code, &.{});
}

fn emit_schema_prog(text: []const u8, fused: ?[]const u32) !usize {
    assert(text.len > 0);
    var env: Env = undefined;
    try env.init(std.testing.allocator);
    defer env.deinit(std.testing.allocator);
    var ts: TestSchema = undefined;
    try ts.init(&env);
    var buf: [32]Inst = undefined;
    const code = prog(&buf, text);
    assert(code.len > 0);
    return emit_case_full(&env, &ts.pc, &ts.sc, code, fused);
}

test "x64 lowering exercises w2b-l5 div/mod, big-int cmp, ctors, folded eq and mat_cur/nxt" {
    _ = try emit_schema_prog(
        \\load_local 0; load_const 4; lt; jmp_false 20
        \\load_local 0; load_local 1; div_floor; load_local 1; mod_op; pop
        \\mk_tuple 0; mk_set 0; pop; pop
        \\load_local 0; mk_record 1 0; field_access 0; load_local 1; eq 1 0 1; pop
        \\load_cur_var 0; load_nxt_var 0; set_cup 0 0 0; ret_val
    , &.{ 2, 3, 16 });
}
