//! Iterative AST domain-inference fallback used when `gpu_lower` cannot lay out a model.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const btor2_builder = @import("btor2_builder.zig");
const btor2_limits = @import("btor2_limits.zig");
const btor2_lowerer = @import("btor2_lowerer.zig");
const btor2_types = @import("btor2_types.zig");
const eval = @import("eval.zig");
const btor2_schema = @import("btor2_schema.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const BtorError = btor2_types.BtorError;
const ModelEnv = eval.ModelEnv;
const ModelSchema = btor2_schema.ModelSchema;
const NodeId = ast.NodeId;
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

const FallbackHint = struct {
    exact: ?VarMeta = null,
    seen_bool: bool = false,
    lo: i64 = std.math.maxInt(i64),
    hi: i64 = std.math.minInt(i64),
    saw_arith: bool = false,
    enums: std.ArrayList(ValueId) = .empty,
};

fn resolve_def_soft(
    env: *ModelEnv,
    cur_env: u32,
    alias: StrId,
    name: StrId,
) BtorError!?ModelEnv.ResolvedDef {
    assert(name != invalid);
    assert(cur_env < env.cells.items.len);
    return env.resolve_def_in_env(cur_env, alias, name) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => null,
    };
}

pub fn fallback_infer_schema(arena: Allocator, env: *ModelEnv) BtorError!ModelSchema {
    const n = env.var_count();
    assert(env.frozen);
    assert(n > 0);
    if (n > 64) return error.Unsupported;
    const hints = try arena.alloc(FallbackHint, n);
    @memset(hints, .{});
    if (env.strings.lookup("TypeOK")) |tn| {
        if (try resolve_def_soft(env, env.root_env(), invalid, tn)) |rd| {
            const def = env.def_of(rd.def);
            if (def.params.len == 0 and def.body != invalid) {
                try scan_domain_hints(arena, env, hints, def.body, rd.env);
            }
        }
    }
    for (env.invariants.items) |p| try scan_domain_hints(arena, env, hints, p.node, p.env);
    for (env.constraints.items) |p| try scan_domain_hints(arena, env, hints, p.node, p.env);
    for (env.init_preds.items) |p| try scan_domain_hints(arena, env, hints, p.node, p.env);
    for (env.actions.items) |a| try scan_domain_hints(arena, env, hints, a.node, a.env);
    return finalize_fallback_hints(arena, env, hints);
}

fn scan_domain_hints(
    arena: Allocator,
    env: *ModelEnv,
    hints: []FallbackHint,
    root: NodeId,
    root_env: u32,
) BtorError!void {
    assert(root != invalid);
    assert(hints.len == env.var_count());
    const Item = struct { node: NodeId, env: u32, depth: u8 };
    var stack: std.ArrayList(Item) = .empty;
    try stack.append(arena, .{ .node = root, .env = root_env, .depth = 0 });
    var steps: u32 = 0;
    while (stack.pop()) |it| : (steps += 1) {
        if (steps >= 16_384) break;
        const e = env.node(it.node);
        switch (e) {
            .op => |op| try scan_domain_op(arena, env, hints, op, it.env, it.depth, &stack),
            .if_expr => |ie| {
                try stack.append(arena, .{ .node = ie.then_br, .env = it.env, .depth = it.depth });
                try stack.append(arena, .{ .node = ie.else_br, .env = it.env, .depth = it.depth });
            },
            .ident => |id| try scan_domain_ident(arena, env, id, it.env, it.depth, &stack),
            .apply => |ap| try scan_domain_apply(arena, env, ap, it.env, it.depth, &stack),
            .let_in => |lt| {
                const lenv = env.bind_let_defs(it.env, lt.defs, lt.insts) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => continue,
                };
                try stack.append(arena, .{ .node = lt.body, .env = lenv, .depth = it.depth });
            },
            .quant => |q| {
                try stack.append(arena, .{ .node = q.body, .env = it.env, .depth = it.depth });
            },
            else => {},
        }
    }
}

fn scan_domain_ident(
    arena: Allocator,
    env: *ModelEnv,
    id: anytype,
    cur_env: u32,
    depth: u8,
    stack: anytype,
) BtorError!void {
    assert(id.name != invalid);
    assert(cur_env < env.cells.items.len);
    if (depth >= 8) return;
    const rd = (try resolve_def_soft(env, cur_env, id.module_alias, id.name)) orelse return;
    const def = env.def_of(rd.def);
    if (def.params.len == 0 and def.body != invalid) {
        try stack.append(arena, .{ .node = def.body, .env = rd.env, .depth = depth + 1 });
    }
}

fn scan_domain_apply(
    arena: Allocator,
    env: *ModelEnv,
    ap: anytype,
    cur_env: u32,
    depth: u8,
    stack: anytype,
) BtorError!void {
    assert(ap.op_name != invalid);
    assert(cur_env < env.cells.items.len);
    if (depth >= 6) return;
    const rd = (try resolve_def_soft(env, cur_env, ap.module_alias, ap.op_name)) orelse return;
    const def = env.def_of(rd.def);
    if (def.body != invalid and def.params.len == ap.args.len) {
        const call_env = env.bind_call_args(rd.env, rd.def, cur_env, env.node_ids(ap.args)) catch
            return;
        try stack.append(arena, .{ .node = def.body, .env = call_env, .depth = depth + 1 });
    }
}

fn scan_domain_op(
    arena: Allocator,
    env: *ModelEnv,
    hints: []FallbackHint,
    op: anytype,
    cur_env: u32,
    depth: u8,
    stack: anytype,
) BtorError!void {
    const args = env.node_ids(op.args);
    assert(args.len > 0 or op.kind == .set_enum or op.kind == .tuple);
    assert(cur_env < env.cells.items.len);
    switch (op.kind) {
        .and_op, .or_op, .conj_list, .disj_list, .imp => {
            for (args) |a| try stack.append(arena, .{ .node = a, .env = cur_env, .depth = depth });
        },
        .in_set => if (args.len == 2) {
            if (var_of_node(env, args[0], cur_env)) |vi| {
                try apply_set_hint(arena, env, &hints[vi], env.vars.items[vi], args[1], cur_env);
            }
        },
        .subseteq => if (args.len == 2) {
            if (var_of_node(env, args[0], cur_env)) |vi| {
                try apply_subset_hint(arena, env, &hints[vi], env.vars.items[vi], args[1], cur_env);
            }
        },
        .eq => if (args.len == 2) {
            try apply_eq_hint(arena, env, hints, args[0], args[1], cur_env);
            try apply_eq_hint(arena, env, hints, args[1], args[0], cur_env);
        },
        .lt, .le, .gt, .ge => if (args.len == 2) {
            if (var_of_node(env, args[0], cur_env)) |vi| {
                note_int_const(env, &hints[vi], args[1], cur_env);
            }
            if (var_of_node(env, args[1], cur_env)) |vi| {
                note_int_const(env, &hints[vi], args[0], cur_env);
            }
        },
        else => {},
    }
}

fn var_of_node(env: *ModelEnv, nid: NodeId, cur_env: u32) ?u32 {
    assert(nid != invalid);
    assert(cur_env < env.cells.items.len);
    var cur = nid;
    const e0 = env.node(cur);
    if (e0 == .op and e0.op.kind == .prime) {
        const args = env.node_ids(e0.op.args);
        if (args.len != 1) return null;
        cur = args[0];
    }
    const e = env.node(cur);
    if (e != .ident or e.ident.module_alias != invalid) return null;
    return env.var_index.get(e.ident.name);
}

fn note_int_const(env: *ModelEnv, h: *FallbackHint, nid: NodeId, cur_env: u32) void {
    assert(nid != invalid);
    assert(cur_env < env.cells.items.len);
    const v = env.eval_const_bounded(nid, cur_env, false, const_eval_budget) catch {
        env.reset_scratch();
        return;
    };
    defer env.reset_scratch();
    if (env.pool.tag(v) == .int_v) {
        const iv = env.pool.int_of(v);
        h.lo = @min(h.lo, iv);
        h.hi = @max(h.hi, iv);
    }
}

fn apply_eq_hint(
    arena: Allocator,
    env: *ModelEnv,
    hints: []FallbackHint,
    lhs: NodeId,
    rhs: NodeId,
    cur_env: u32,
) BtorError!void {
    assert(lhs != invalid);
    assert(rhs != invalid);
    assert(hints.len == env.var_count());
    const vi = var_of_node(env, lhs, cur_env) orelse return;
    const h = &hints[vi];
    const rhs_e = env.node(rhs);
    if (rhs_e == .op and (rhs_e.op.kind == .add or rhs_e.op.kind == .sub or
        rhs_e.op.kind == .mul or rhs_e.op.kind == .div_floor or rhs_e.op.kind == .mod_op))
    {
        h.saw_arith = true;
    }
    const v = env.eval_const_bounded(rhs, cur_env, false, const_eval_budget) catch {
        env.reset_scratch();
        return;
    };
    const perm = env.pool.promote(v) catch {
        env.reset_scratch();
        return;
    };
    env.reset_scratch();
    switch (env.pool.tag(perm)) {
        .bool_v => h.seen_bool = true,
        .int_v => {
            const iv = env.pool.int_of(perm);
            h.lo = @min(h.lo, iv);
            h.hi = @max(h.hi, iv);
        },
        .str_v, .model_v => try append_unique_val(arena, &env.pool, &h.enums, perm),
        else => {},
    }
}

fn apply_subset_hint(
    arena: Allocator,
    env: *ModelEnv,
    h: *FallbackHint,
    vname: StrId,
    set_node: NodeId,
    cur_env: u32,
) BtorError!void {
    assert(vname != invalid);
    assert(set_node != invalid);
    if (h.exact != null) return;
    var elems: std.ArrayList(ValueId) = .empty;
    defer elems.deinit(env.gpa);
    env.eval_set_elements(set_node, cur_env, &elems) catch {
        env.reset_scratch();
        return;
    };
    if (elems.items.len > max_bv_bits) return;
    const vals = try arena.dupe(ValueId, elems.items);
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
    arena: Allocator,
    env: *ModelEnv,
    h: *FallbackHint,
    vname: StrId,
    set_node: NodeId,
    cur_env: u32,
) BtorError!void {
    assert(vname != invalid);
    assert(set_node != invalid);
    if (h.exact != null) return;
    const se = env.node(set_node);
    if (se == .op and se.op.kind == .powerset) {
        const args = env.node_ids(se.op.args);
        if (args.len == 1) return apply_subset_hint(arena, env, h, vname, args[0], cur_env);
    }
    if (se == .op and se.op.kind == .fcn_set) {
        const args = env.node_ids(se.op.args);
        if (args.len == 2) {
            if (try try_fcn_domain(arena, env, vname, args[0], args[1], cur_env)) |vm| {
                h.exact = vm;
                return;
            }
        }
    }
    if (se == .record_set) {
        if (try try_rec_domain(arena, env, vname, se.record_set, cur_env)) |vm| {
            h.exact = vm;
            return;
        }
    }
    if (try try_scalar_set_domain(arena, env, set_node, cur_env)) |sc| {
        h.exact = .{ .kind = .scalar, .name = vname, .scalar = sc };
    }
}

fn try_fcn_domain(
    arena: Allocator,
    env: *ModelEnv,
    vname: StrId,
    dom_node: NodeId,
    rng_node: NodeId,
    cur_env: u32,
) BtorError!?VarMeta {
    assert(vname != invalid);
    assert(dom_node != invalid);
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(env.gpa);
    env.eval_set_elements(dom_node, cur_env, &keys) catch {
        env.reset_scratch();
        return null;
    };
    if (keys.items.len == 0 or keys.items.len > 64) return null;
    const sc = (try try_scalar_set_domain(arena, env, rng_node, cur_env)) orelse return null;
    return .{
        .kind = .function,
        .name = vname,
        .scalar = sc,
        .fcn_keys = try arena.dupe(ValueId, keys.items),
    };
}

fn try_rec_domain(
    arena: Allocator,
    env: *ModelEnv,
    vname: StrId,
    fields_range: ast.RangeSlice,
    cur_env: u32,
) BtorError!?VarMeta {
    assert(vname != invalid);
    const fns = ast.AstStore.get_slice(ast.FieldNode, &env.store.field_nodes, fields_range);
    if (fns.len == 0 or fns.len > 64) return null;
    const out = try arena.alloc(RecFieldMeta, fns.len);
    for (fns, 0..) |fn_node, i| {
        const sc = (try try_scalar_set_domain(arena, env, fn_node.node, cur_env)) orelse
            return null;
        out[i] = .{ .name = fn_node.name, .dom = sc, .state_idx = 0 };
    }
    return .{ .kind = .record, .name = vname, .rec_fields = out };
}

fn try_scalar_set_domain(
    arena: Allocator,
    env: *ModelEnv,
    set_node: NodeId,
    cur_env: u32,
) BtorError!?ScalarDomain {
    assert(set_node != invalid);
    assert(cur_env < env.cells.items.len);
    const v = env.eval_const_bounded(set_node, cur_env, false, const_eval_budget) catch {
        env.reset_scratch();
        return null;
    };
    if (env.pool.tag(v) == .interval) {
        const lo = env.pool.get(v).i;
        const hi = env.pool.interval_hi(v);
        env.reset_scratch();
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
    env.reset_scratch();
    var elems: std.ArrayList(ValueId) = .empty;
    defer elems.deinit(env.gpa);
    env.eval_set_elements(set_node, cur_env, &elems) catch {
        env.reset_scratch();
        return null;
    };
    if (elems.items.len == 0 or elems.items.len > 512) return null;
    return classify_set_elements(arena, &env.pool, elems.items);
}

fn classify_set_elements(
    arena: Allocator,
    pool: *const value.ValuePool,
    items: []const ValueId,
) BtorError!?ScalarDomain {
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
    const vals = try arena.dupe(ValueId, items);
    const mc: u64 = vals.len - 1;
    return .{ .kind = .enumeration, .vals = vals, .width = bit_width_u64(mc), .max_code = mc };
}

fn finalize_fallback_hints(
    arena: Allocator,
    env: *ModelEnv,
    hints: []const FallbackHint,
) BtorError!ModelSchema {
    const n = hints.len;
    assert(n == env.var_count());
    assert(n > 0);
    const vars = try arena.alloc(VarMeta, n);
    var exact_all = true;
    var max_mag: u64 = 16;
    for (hints, 0..) |h, i| {
        const vname = env.vars.items[i];
        if (h.exact) |vm| {
            vars[i] = vm;
            note_var_mag(vm, &max_mag);
            continue;
        }
        if (h.seen_bool and h.lo > h.hi and h.enums.items.len == 0) {
            vars[i] = .{
                .kind = .scalar,
                .name = vname,
                .scalar = .{ .kind = .boolean, .width = 1, .max_code = 1 },
            };
        } else if (h.lo <= h.hi and !h.seen_bool and h.enums.items.len == 0) {
            const lo_i: i32 = if (h.saw_arith)
                @intCast(@max(@as(i64, -128), @min(h.lo, 0)))
            else
                @intCast(std.math.clamp(h.lo, std.math.minInt(i32), std.math.maxInt(i32)));
            const hi_i: i32 = if (h.saw_arith)
                @intCast(@min(@as(i64, 32767), @max(h.hi * 4 + 16, 127)))
            else
                @intCast(std.math.clamp(h.hi, std.math.minInt(i32), std.math.maxInt(i32)));
            if (h.saw_arith) exact_all = false;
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
        } else if (h.enums.items.len > 0 and !h.seen_bool and h.lo > h.hi) {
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
    scan_ast_int_literals(env, &max_mag);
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

pub fn scan_ast_int_literals(env: *const ModelEnv, max_mag: *u64) void {
    assert(env.frozen);
    assert(max_mag.* >= 1);
    for (env.store.nodes.items) |n| {
        if (n == .int_lit) {
            const mag = @abs(n.int_lit);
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
