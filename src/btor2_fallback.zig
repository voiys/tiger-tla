//! Iterative CoreIR domain-inference fallback used when `gpu_lower` cannot lay out a model.
const std = @import("std");
const assert = std.debug.assert;
const btor2_builder = @import("btor2_builder.zig");
const btor2_limits = @import("btor2_limits.zig");
const btor2_lowerer = @import("btor2_lowerer.zig");
const btor2_schema = @import("btor2_schema.zig");
const btor2_types = @import("btor2_types.zig");
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const typecheck = @import("typecheck.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const BtorError = btor2_types.BtorError;
const CoreIr = core_ir.CoreIr;
const CoreModel = core_ir.CoreModel;
const ExprId = core_ir.ExprId;
const ModelSchema = btor2_schema.ModelSchema;
const RecFieldMeta = btor2_types.RecFieldMeta;
const ScalarDomain = btor2_types.ScalarDomain;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const VarMeta = btor2_types.VarMeta;
const bit_width_u64 = btor2_builder.bit_width_u64;
const const_eval_budget = btor2_limits.const_eval_budget;
const find_val_index = btor2_lowerer.find_val_index;
const invalid = intern.invalid_id;
const mask_bits64 = btor2_types.mask_bits64;
const max_bv_bits = btor2_types.max_bv_bits;
const none_val = value.none;

// ---- fallback iterative domain inference (handles specs >511 bits or missing TypeOK) ----

const FallbackCtx = struct {
    arena: Allocator,
    model: *const CoreModel,
    pool: *value.ValuePool,
    std_ctx: *stdlib.Ctx,
    strings: *const intern.StringPool,
};

const FallbackHint = struct {
    exact: ?VarMeta = null,
    seen_bool: bool = false,
    hint_bool: bool = false,
    lo: i64 = std.math.maxInt(i64),
    hi: i64 = std.math.minInt(i64),
    saw_arith: bool = false,
    hint_int: bool = false,
    enums: std.ArrayList(ValueId) = .empty,
};

const ScanItem = struct { expr: ExprId, depth: u8 };

pub fn fallback_infer_schema(
    arena: Allocator,
    model: *const CoreModel,
    pool: *value.ValuePool,
    std_ctx: *stdlib.Ctx,
    strings: *const intern.StringPool,
    type_hints: ?*const typecheck.TypedHints,
) BtorError!ModelSchema {
    const n = model.var_count;
    assert(n > 0);
    assert(pool.consistent());
    if (n > 64) return error.Unsupported;
    const fc: FallbackCtx = .{
        .arena = arena,
        .model = model,
        .pool = pool,
        .std_ctx = std_ctx,
        .strings = strings,
    };
    const hints = try arena.alloc(FallbackHint, n);
    @memset(hints, .{});
    if (type_hints) |th| seed_fallback_hints(model.var_names, th, hints);
    for (model.defs) |d| {
        if (d.params.len == 0 and std.mem.eql(u8, strings.get(d.name), "TypeOK")) {
            try scan_domain_hints(fc, hints, d.body);
            break;
        }
    }
    const kinds = [_]core_ir.PinsKind{ .invariant, .constraint, .init, .action };
    for (kinds) |k| {
        for (model.groups) |g| {
            if (g.kind == k) try scan_domain_hints(fc, hints, g.root);
        }
    }
    return finalize_fallback_hints(fc, hints);
}

fn seed_fallback_hints(
    var_names: []const StrId,
    th: *const typecheck.TypedHints,
    hints: []FallbackHint,
) void {
    assert(var_names.len == hints.len);
    assert(hints.len > 0);
    for (var_names, hints) |vname, *h| {
        const tid = th.var_type_of(vname) orelse continue;
        switch (th.node_at(tid)) {
            .bool_t => h.hint_bool = true,
            .int => h.hint_int = true,
            else => {},
        }
    }
}

fn eval_const_soft(fc: FallbackCtx, id: ExprId) BtorError!?ValueId {
    assert(id < fc.model.ir.tags.len);
    assert(fc.pool.consistent());
    return core_eval.eval_const_bounded(
        fc.pool.gpa,
        fc.model,
        fc.pool,
        fc.std_ctx,
        id,
        const_eval_budget,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MayErrorSoundnessViolation => unreachable,
    };
}

fn eval_set_elems_soft(fc: FallbackCtx, set_expr: ExprId, max_len: usize) BtorError!?[]ValueId {
    assert(set_expr < fc.model.ir.tags.len);
    assert(fc.pool.consistent());
    const v = (try eval_const_soft(fc, set_expr)) orelse return null;
    if (!fc.pool.is_set(v)) return null;
    const en = fc.pool.elems(v) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    const cnt = fc.pool.elem_count(en);
    if (cnt > max_len) return null;
    const out = try fc.arena.alloc(ValueId, cnt);
    for (0..cnt) |k| out[k] = fc.pool.elem_at(en, @intCast(k));
    return out;
}

fn scan_domain_hints(fc: FallbackCtx, hints: []FallbackHint, root: ExprId) BtorError!void {
    const ir = &fc.model.ir;
    assert(root < ir.tags.len);
    assert(hints.len == fc.model.var_count);
    var stack: std.ArrayList(ScanItem) = .empty;
    try stack.append(fc.arena, .{ .expr = root, .depth = 0 });
    var steps: u32 = 0;
    while (stack.pop()) |it| : (steps += 1) {
        if (steps >= 16_384) break;
        switch (ir.tags[it.expr]) {
            .op => try scan_domain_op(fc, hints, it.expr, it.depth, &stack),
            .if_expr => {
                try stack.append(fc.arena, .{ .expr = ir.b[it.expr], .depth = it.depth });
                try stack.append(fc.arena, .{ .expr = ir.c[it.expr], .depth = it.depth });
            },
            .op_call => try scan_domain_op_call(fc, it.expr, it.depth, &stack),
            .let_bind => try stack.append(fc.arena, .{ .expr = ir.c[it.expr], .depth = it.depth }),
            .quant_all, .quant_ex => {
                try stack.append(fc.arena, .{ .expr = ir.c[it.expr], .depth = it.depth });
            },
            else => {},
        }
    }
}

fn scan_domain_op_call(
    fc: FallbackCtx,
    id: ExprId,
    depth: u8,
    stack: *std.ArrayList(ScanItem),
) BtorError!void {
    const ir = &fc.model.ir;
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .op_call);
    if (depth >= 8) return;
    const sinfo = ir.syms[ir.a[id]];
    if (sinfo.def_idx == invalid or sinfo.def_idx >= fc.model.defs.len) return;
    const def = fc.model.defs[sinfo.def_idx];
    if (def.is_recursive or def.params.len != 0) return;
    try stack.append(fc.arena, .{ .expr = def.body, .depth = depth + 1 });
}

fn scan_domain_op(
    fc: FallbackCtx,
    hints: []FallbackHint,
    id: ExprId,
    depth: u8,
    stack: *std.ArrayList(ScanItem),
) BtorError!void {
    const ir = &fc.model.ir;
    const kind = ir.op_of(id);
    const args = ir.ids_slice(ir.b[id], ir.c[id]);
    assert(args.len > 0 or kind == .set_enum or kind == .tuple);
    assert(hints.len == fc.model.var_count);
    switch (kind) {
        .and_, .or_, .imp => {
            for (args) |a| try stack.append(fc.arena, .{ .expr = a, .depth = depth });
        },
        .in_set => if (args.len == 2) {
            if (var_of_node(ir, args[0])) |vi| {
                try apply_set_hint(fc, &hints[vi], fc.model.var_names[vi], args[1]);
            }
        },
        .subseteq => if (args.len == 2) {
            if (var_of_node(ir, args[0])) |vi| {
                try apply_subset_hint(fc, &hints[vi], fc.model.var_names[vi], args[1]);
            }
        },
        .eq => if (args.len == 2) {
            try apply_eq_hint(fc, hints, args[0], args[1]);
            try apply_eq_hint(fc, hints, args[1], args[0]);
        },
        .lt, .le, .gt, .ge => if (args.len == 2) {
            if (var_of_node(ir, args[0])) |vi| try note_int_const(fc, &hints[vi], args[1]);
            if (var_of_node(ir, args[1])) |vi| try note_int_const(fc, &hints[vi], args[0]);
        },
        else => {},
    }
}

fn var_of_node(ir: *const CoreIr, id: ExprId) ?u32 {
    assert(id < ir.tags.len);
    assert(ir.tags.len == ir.a.len);
    if (ir.tags[id] != .state_var) return null;
    return ir.a[id];
}

fn note_int_const(fc: FallbackCtx, h: *FallbackHint, id: ExprId) BtorError!void {
    assert(id < fc.model.ir.tags.len);
    assert(fc.pool.consistent());
    const v = (try eval_const_soft(fc, id)) orelse return;
    if (fc.pool.tag(v) == .int_v) {
        const iv = fc.pool.int_of(v);
        h.lo = @min(h.lo, iv);
        h.hi = @max(h.hi, iv);
    }
}

fn apply_eq_hint(
    fc: FallbackCtx,
    hints: []FallbackHint,
    lhs: ExprId,
    rhs: ExprId,
) BtorError!void {
    const ir = &fc.model.ir;
    assert(lhs < ir.tags.len);
    assert(rhs < ir.tags.len);
    const vi = var_of_node(ir, lhs) orelse return;
    const h = &hints[vi];
    if (ir.tags[rhs] == .op) {
        const ok = ir.op_of(rhs);
        if (ok == .add or ok == .sub or ok == .mul or ok == .div_floor or ok == .mod_op) {
            h.saw_arith = true;
        }
    }
    const v = (try eval_const_soft(fc, rhs)) orelse return;
    switch (fc.pool.tag(v)) {
        .bool_v => h.seen_bool = true,
        .int_v => {
            const iv = fc.pool.int_of(v);
            h.lo = @min(h.lo, iv);
            h.hi = @max(h.hi, iv);
        },
        .str_v, .model_v => try append_unique_val(fc.arena, fc.pool, &h.enums, v),
        else => {},
    }
}

fn apply_subset_hint(
    fc: FallbackCtx,
    h: *FallbackHint,
    vname: StrId,
    set_expr: ExprId,
) BtorError!void {
    assert(vname != invalid);
    assert(set_expr < fc.model.ir.tags.len);
    if (h.exact != null) return;
    const vals = (try eval_set_elems_soft(fc, set_expr, max_bv_bits)) orelse return;
    h.exact = .{ .kind = .scalar, .name = vname, .scalar = subset_domain(vals) };
}

/// Bitset domain over `vals`: one bit per element (`max_code` saturates beyond 64 elements).
pub fn subset_domain(vals: []const ValueId) ScalarDomain {
    assert(vals.len <= max_bv_bits);
    const w: u32 = @max(@as(u32, 1), @as(u32, @intCast(vals.len)));
    const mc: u64 = if (vals.len == 0)
        0
    else if (vals.len <= 64)
        mask_bits64(@intCast(vals.len))
    else
        std.math.maxInt(u64);
    return .{ .kind = .subset, .vals = vals, .width = w, .max_code = mc };
}

fn apply_set_hint(
    fc: FallbackCtx,
    h: *FallbackHint,
    vname: StrId,
    set_expr: ExprId,
) BtorError!void {
    const ir = &fc.model.ir;
    assert(vname != invalid);
    assert(set_expr < ir.tags.len);
    if (h.exact != null) return;
    if (ir.tags[set_expr] == .op) {
        const ok = ir.op_of(set_expr);
        const args = ir.ids_slice(ir.b[set_expr], ir.c[set_expr]);
        if (ok == .powerset and args.len == 1) {
            return apply_subset_hint(fc, h, vname, args[0]);
        }
        if (ok == .fcn_set and args.len == 2) {
            if (try try_fcn_domain(fc, vname, args[0], args[1])) |vm| {
                h.exact = vm;
                return;
            }
        }
    }
    if (ir.tags[set_expr] == .record_set) {
        if (try try_rec_domain(fc, vname, set_expr)) |vm| {
            h.exact = vm;
            return;
        }
    }
    if (try try_scalar_set_domain(fc, set_expr)) |sc| {
        h.exact = .{ .kind = .scalar, .name = vname, .scalar = sc };
    }
}

fn try_fcn_domain(
    fc: FallbackCtx,
    vname: StrId,
    dom_expr: ExprId,
    rng_expr: ExprId,
) BtorError!?VarMeta {
    assert(vname != invalid);
    assert(dom_expr < fc.model.ir.tags.len);
    const keys = (try eval_set_elems_soft(fc, dom_expr, 64)) orelse return null;
    if (keys.len == 0) return null;
    const sc = (try try_scalar_set_domain(fc, rng_expr)) orelse return null;
    return .{ .kind = .function, .name = vname, .scalar = sc, .fcn_keys = keys };
}

fn try_rec_domain(fc: FallbackCtx, vname: StrId, rec_expr: ExprId) BtorError!?VarMeta {
    const ir = &fc.model.ir;
    assert(vname != invalid);
    assert(ir.tags[rec_expr] == .record_set);
    const fns = ir.fields_slice(ir.a[rec_expr], ir.b[rec_expr]);
    if (fns.len == 0 or fns.len > 64) return null;
    const out = try fc.arena.alloc(RecFieldMeta, fns.len);
    for (fns, 0..) |fn_node, i| {
        const sc = (try try_scalar_set_domain(fc, fn_node.expr)) orelse return null;
        out[i] = .{ .name = fn_node.name, .dom = sc, .state_idx = 0 };
    }
    return .{ .kind = .record, .name = vname, .rec_fields = out };
}

fn try_scalar_set_domain(fc: FallbackCtx, set_expr: ExprId) BtorError!?ScalarDomain {
    assert(set_expr < fc.model.ir.tags.len);
    assert(fc.pool.consistent());
    const v = (try eval_const_soft(fc, set_expr)) orelse return null;
    if (fc.pool.tag(v) == .interval) {
        const lo = fc.pool.get(v).i;
        const hi = fc.pool.interval_hi(v);
        if (lo > hi) return null;
        const lo32 = std.math.cast(i32, lo) orelse return null;
        const hi32 = std.math.cast(i32, hi) orelse return null;
        const span: u64 = @intCast(hi - lo);
        return .{
            .kind = .integer,
            .lo = lo32,
            .hi = hi32,
            .width = bit_width_u64(span),
            .max_code = span,
        };
    }
    const items = (try eval_set_elems_soft(fc, set_expr, 512)) orelse return null;
    if (items.len == 0) return null;
    return classify_set_elements(fc.pool, items);
}

fn classify_set_elements(
    pool: *const value.ValuePool,
    items: []const ValueId,
) ?ScalarDomain {
    assert(items.len > 0);
    assert(pool.consistent());
    var all_bool = true;
    var all_int = true;
    var lo: i64 = std.math.maxInt(i64);
    var hi: i64 = std.math.minInt(i64);
    for (items) |it| {
        const t = pool.tag(it);
        if (t != .bool_v) all_bool = false;
        if (t != .int_v) {
            all_int = false;
        } else {
            const iv = pool.int_of(it);
            lo = @min(lo, iv);
            hi = @max(hi, iv);
        }
    }
    if (all_bool) return .{ .kind = .boolean, .width = 1, .max_code = 1 };
    if (all_int and lo <= hi and hi - lo < 1 << 20) {
        const lo32 = std.math.cast(i32, lo) orelse return null;
        const hi32 = std.math.cast(i32, hi) orelse return null;
        const span: u64 = @intCast(hi - lo);
        return .{
            .kind = .integer,
            .lo = lo32,
            .hi = hi32,
            .width = bit_width_u64(span),
            .max_code = span,
        };
    }
    const mc: u64 = items.len - 1;
    return .{ .kind = .enumeration, .vals = items, .width = bit_width_u64(mc), .max_code = mc };
}

fn finalize_fallback_hints(fc: FallbackCtx, hints: []const FallbackHint) BtorError!ModelSchema {
    const n = hints.len;
    assert(n == fc.model.var_count);
    assert(n > 0);
    const vars = try fc.arena.alloc(VarMeta, n);
    var exact_all = true;
    var max_mag: u64 = 16;
    for (hints, 0..) |h, i| {
        const vname = fc.model.var_names[i];
        if (h.exact) |vm| {
            const bool_conflict = (h.seen_bool or h.hint_bool) and
                (vm.kind != .scalar or vm.scalar.kind != .boolean);
            const int_conflict = (h.saw_arith or h.hint_int) and
                (vm.kind != .scalar or vm.scalar.kind != .integer);
            if (bool_conflict or int_conflict) return error.Unsupported;
            vars[i] = vm;
            note_var_mag(vm, &max_mag);
            continue;
        }
        if (h.seen_bool and !h.hint_int and h.lo > h.hi and h.enums.items.len == 0) {
            vars[i] = .{
                .kind = .scalar,
                .name = vname,
                .scalar = .{ .kind = .boolean, .width = 1, .max_code = 1 },
            };
        } else if (h.lo <= h.hi and !h.seen_bool and !h.hint_bool and h.enums.items.len == 0) {
            const widen_int = h.saw_arith or h.hint_int;
            const lo_i: i32 = if (widen_int)
                @intCast(@max(@as(i64, -128), @min(h.lo, 0)))
            else
                @intCast(std.math.clamp(h.lo, std.math.minInt(i32), std.math.maxInt(i32)));
            const hi_i: i32 = if (widen_int)
                @intCast(@min(@as(i64, 32767), @max(h.hi * 4 + 16, 127)))
            else
                @intCast(std.math.clamp(h.hi, std.math.minInt(i32), std.math.maxInt(i32)));
            if (widen_int) exact_all = false;
            const span: u64 = @intCast(@as(i64, hi_i) - @as(i64, lo_i));
            vars[i] = .{
                .kind = .scalar,
                .name = vname,
                .scalar = .{
                    .kind = .integer,
                    .lo = lo_i,
                    .hi = hi_i,
                    .width = bit_width_u64(span),
                    .max_code = span,
                },
            };
            note_var_mag(vars[i], &max_mag);
        } else if (h.enums.items.len > 0 and !h.seen_bool and !h.hint_bool and !h.saw_arith and
            !h.hint_int and h.lo > h.hi)
        {
            const mc: u64 = h.enums.items.len - 1;
            vars[i] = .{
                .kind = .scalar,
                .name = vname,
                .scalar = .{
                    .kind = .enumeration,
                    .vals = h.enums.items,
                    .width = bit_width_u64(mc),
                    .max_code = mc,
                },
            };
        } else {
            return error.Unsupported;
        }
    }
    scan_int_literals(fc.model, &max_mag);
    return .{ .vars = vars, .int_width = pick_int_width(max_mag), .exact_domains = exact_all };
}

fn note_var_mag(vm: VarMeta, max_mag: *u64) void {
    assert(max_mag.* >= 1);
    assert(vm.name != invalid);
    if (vm.kind == .record) {
        for (vm.rec_fields) |rf| {
            if (rf.dom.kind == .integer) {
                const lo_a = @abs(@as(i64, rf.dom.lo));
                const hi_a = @abs(@as(i64, rf.dom.hi));
                max_mag.* = @max(max_mag.*, @max(lo_a, hi_a));
            }
        }
        return;
    }
    if (vm.scalar.kind == .integer) {
        max_mag.* = @max(
            max_mag.*,
            @max(@abs(@as(i64, vm.scalar.lo)), @abs(@as(i64, vm.scalar.hi))),
        );
    }
}

pub fn scan_int_literals(model: *const CoreModel, max_mag: *u64) void {
    const ir = &model.ir;
    assert(ir.tags.len == ir.a.len);
    assert(max_mag.* >= 1);
    for (ir.tags, 0..) |tag, i| {
        if (tag == .int_lit) {
            const mag = @abs(ir.int_lit_val(@intCast(i)));
            if (mag < (@as(u64, 1) << 62)) max_mag.* = @max(max_mag.*, mag);
        }
    }
}

pub fn pick_int_width(max_mag: u64) u32 {
    assert(max_mag >= 1);
    const w: u32 = if (max_mag <= 2048)
        16
    else if (max_mag <= 100_000_000)
        32
    else
        64;
    assert(w == 16 or w == 32 or w == 64);
    return w;
}

fn append_unique_val(
    arena: Allocator,
    pool: *value.ValuePool,
    list: *std.ArrayList(ValueId),
    v: ValueId,
) BtorError!void {
    assert(v != none_val);
    assert(list.items.len <= 512);
    if ((try find_val_index(pool, list.items, v)) != null) return;
    if (list.items.len >= 512) return error.Unsupported;
    try list.append(arena, v);
}
