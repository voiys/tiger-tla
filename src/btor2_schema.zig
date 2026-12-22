//! Model schema construction: variable layouts from `gpu_lower` and imported values.
const std = @import("std");
const assert = std.debug.assert;
const btor2_builder = @import("btor2_builder.zig");
const btor2_fallback = @import("btor2_fallback.zig");
const btor2_types = @import("btor2_types.zig");
const core_ir = @import("core_ir.zig");
const eval = @import("eval.zig");
const gpu_lower = @import("gpu_lower.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const BtorError = btor2_types.BtorError;
const CoreModel = core_ir.CoreModel;
const ModelEnv = eval.ModelEnv;
const RecFieldMeta = btor2_types.RecFieldMeta;
const ScalarDomain = btor2_types.ScalarDomain;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const VarMeta = btor2_types.VarMeta;
const bit_width_u64 = btor2_builder.bit_width_u64;
const fallback_infer_schema = btor2_fallback.fallback_infer_schema;
const invalid = intern.invalid_id;
const max_bv_bits = btor2_types.max_bv_bits;
const none_val = value.none;
const pick_int_width = btor2_fallback.pick_int_width;
const scan_int_literals = btor2_fallback.scan_int_literals;
const subset_domain = btor2_fallback.subset_domain;

// ==================================================================== Domain & schema inference

pub const ModelSchema = struct {
    vars: []VarMeta,
    int_width: u32,
    exact_domains: bool,
};

pub fn build_schema(
    gpa: Allocator,
    arena: Allocator,
    env: *ModelEnv,
    model: *const CoreModel,
    dst_pool: *value.ValuePool,
    std_ctx: *stdlib.Ctx,
) BtorError!ModelSchema {
    assert(env.frozen);
    assert(model.var_count > 0);
    if (gpu_lower.infer_btor_layout(gpa, env)) |retained_val| {
        var retained = retained_val;
        defer retained.deinit(gpa);
        return schema_from_lower(arena, env, model, dst_pool, &retained);
    } else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return fallback_infer_schema(
            arena,
            model,
            dst_pool,
            std_ctx,
            env.strings,
            if (env.var_type_hints) |*h| h else null,
        ),
    }
}

fn schema_from_lower(
    arena: Allocator,
    env: *ModelEnv,
    model: *const CoreModel,
    dst_pool: *value.ValuePool,
    retained: *const gpu_lower.RetainedBtorLayout,
) BtorError!ModelSchema {
    const n = model.var_count;
    assert(retained.vars.len == n);
    assert(n > 0);
    const vars = try arena.alloc(VarMeta, n);
    var max_mag: u64 = 16;
    for (retained.vars, 0..) |dom, vi| {
        const vname = model.var_names[vi];
        vars[vi] = try convert_bp_var(
            arena,
            env,
            dst_pool,
            retained.decode_pool,
            vname,
            dom,
            &max_mag,
        );
    }
    scan_int_literals(model, &max_mag);
    const iw = pick_int_width(max_mag);
    return .{ .vars = vars, .int_width = iw, .exact_domains = true };
}

fn convert_bp_var(
    arena: Allocator,
    env: *ModelEnv,
    dst: *value.ValuePool,
    src: *const value.ValuePool,
    vname: StrId,
    dom: gpu_lower.BtorVarDom,
    max_mag: *u64,
) BtorError!VarMeta {
    assert(vname != invalid);
    assert(src != dst);
    return switch (dom) {
        .boolean => scalar_var(arena, dst, src, vname, .boolean, max_mag),
        .integer => |r| scalar_var(arena, dst, src, vname, .{ .integer = r }, max_mag),
        .enumeration => |xs| scalar_var(arena, dst, src, vname, .{ .enumeration = xs }, max_mag),
        .subset => |xs| scalar_var(arena, dst, src, vname, .{ .subset = xs }, max_mag),
        .function => |f| blk: {
            const keys = try import_value_slice(arena, src, dst, f.keys);
            const elem = try convert_bp_scalar(arena, dst, src, f.elem, max_mag);
            break :blk .{ .kind = .function, .name = vname, .scalar = elem, .fcn_keys = keys };
        },
        .record => |fields| blk: {
            const out = try arena.alloc(RecFieldMeta, fields.len);
            for (fields, 0..) |rf, i| {
                const name_txt = src.strings.get(rf.name);
                const sid = try env.strings.intern(env.gpa, name_txt);
                out[i] = .{
                    .name = sid,
                    .dom = try convert_bp_scalar(arena, dst, src, rf.scalar, max_mag),
                    .state_idx = 0,
                };
            }
            break :blk .{ .kind = .record, .name = vname, .rec_fields = out };
        },
        .sequence => |s| .{
            .kind = .sequence,
            .name = vname,
            .scalar = try convert_bp_scalar(arena, dst, src, s.elem, max_mag),
            .seq_cap = s.capacity,
        },
    };
}

fn scalar_var(
    arena: Allocator,
    dst: *value.ValuePool,
    src: *const value.ValuePool,
    vname: StrId,
    sc: gpu_lower.BtorScalar,
    max_mag: *u64,
) BtorError!VarMeta {
    assert(vname != invalid);
    assert(src != dst);
    return .{
        .kind = .scalar,
        .name = vname,
        .scalar = try convert_bp_scalar(arena, dst, src, sc, max_mag),
    };
}

fn convert_bp_scalar(
    arena: Allocator,
    dst: *value.ValuePool,
    src: *const value.ValuePool,
    sc: gpu_lower.BtorScalar,
    max_mag: *u64,
) BtorError!ScalarDomain {
    assert(src != dst);
    assert(max_mag.* >= 1);
    return switch (sc) {
        .boolean => .{ .kind = .boolean, .width = 1, .max_code = 1 },
        .integer => |r| blk: {
            assert(r.lo <= r.hi);
            const span: u64 = @intCast(@as(i64, r.hi) - @as(i64, r.lo));
            const mag = @max(@abs(@as(i64, r.lo)), @abs(@as(i64, r.hi)));
            max_mag.* = @max(max_mag.*, mag);
            break :blk .{
                .kind = .integer,
                .lo = r.lo,
                .hi = r.hi,
                .width = bit_width_u64(span),
                .max_code = span,
            };
        },
        .enumeration => |ids| blk: {
            if (ids.len == 0) return error.Unsupported;
            const vals = try import_value_slice(arena, src, dst, ids);
            const mc: u64 = vals.len - 1;
            break :blk .{
                .kind = .enumeration,
                .vals = vals,
                .width = bit_width_u64(mc),
                .max_code = mc,
            };
        },
        .subset => |ids| blk: {
            if (ids.len > max_bv_bits) return error.Unsupported;
            const vals = try import_value_slice(arena, src, dst, ids);
            break :blk subset_domain(vals);
        },
    };
}

fn import_value_slice(
    arena: Allocator,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    ids: []const ValueId,
) BtorError![]const ValueId {
    assert(src != dst);
    assert(ids.len <= 1024);
    const out = try arena.alloc(ValueId, ids.len);
    for (ids, 0..) |id, i| {
        const imported = try import_value(src, dst, id);
        out[i] = dst.promote(imported) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return error.EvalFailed,
        };
    }
    return out;
}

fn import_value(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    root: ValueId,
) BtorError!ValueId {
    assert(src != dst);
    assert(root != none_val);
    const CopyTask = struct { id: ValueId, build: bool = false };
    var work: std.ArrayList(CopyTask) = .empty;
    defer work.deinit(dst.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(dst.gpa);
    try work.append(dst.gpa, .{ .id = root });
    var steps: u32 = 0;
    while (work.pop()) |task| : (steps += 1) {
        if (steps >= 16_384) return error.Unsupported;
        const e = src.get(task.id);
        if (try import_leaf(src, dst, task.id, e)) |leaf| {
            try vals.append(dst.gpa, leaf);
            continue;
        }
        const child_count: usize = if (e.tag == .fcn) e.n * 2 else e.n;
        const start: usize = if (e.tag == .record) e.n else 0;
        if (!task.build) {
            try work.append(dst.gpa, .{ .id = task.id, .build = true });
            var k = child_count + start;
            while (k > start) {
                k -= 1;
                try work.append(dst.gpa, .{ .id = src.kid(task.id, @intCast(k)) });
            }
            continue;
        }
        assert(vals.items.len >= child_count);
        const base = vals.items.len - child_count;
        const built = try build_imported_compound(src, dst, task.id, e, vals.items[base..]);
        vals.shrinkRetainingCapacity(base);
        try vals.append(dst.gpa, built);
    }
    assert(vals.items.len == 1);
    return vals.items[0];
}

fn import_leaf(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    id: ValueId,
    e: value.Entry,
) BtorError!?ValueId {
    assert(src != dst);
    assert(id != none_val);
    return switch (e.tag) {
        .bool_v => dst.mk_bool(e.i != 0),
        .int_v => dst.mk_int(e.i) catch return error.EvalFailed,
        .str_v => blk: {
            const sid = try dst.strings.intern(dst.gpa, src.strings.get(e.a));
            break :blk dst.mk_str(sid) catch return error.OutOfMemory;
        },
        .model_v => blk: {
            const sid = try dst.strings.intern(dst.gpa, src.strings.get(e.a));
            break :blk dst.mk_model(sid) catch return error.OutOfMemory;
        },
        .interval => dst.mk_interval(e.i, src.interval_hi(id)) catch return error.EvalFailed,
        else => null,
    };
}

fn build_imported_compound(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    id: ValueId,
    e: value.Entry,
    kids: []const ValueId,
) BtorError!ValueId {
    assert(src != dst);
    assert(kids.len == e.n or kids.len == 2 * e.n);
    return switch (e.tag) {
        .tuple => dst.mk_tuple(kids) catch return error.EvalFailed,
        .set_enum => dst.mk_set(kids) catch return error.EvalFailed,
        .fcn => dst.mk_fcn_pairs(kids[0..e.n], kids[e.n..]) catch return error.EvalFailed,
        .record => blk: {
            if (e.n > 64) return error.Unsupported;
            var names: [64]StrId = undefined;
            for (0..e.n) |i| {
                const src_s = src.kid(id, @intCast(i));
                names[i] = try dst.strings.intern(dst.gpa, src.strings.get(src_s));
            }
            break :blk dst.mk_record(names[0..e.n], kids) catch return error.EvalFailed;
        },
        else => error.Unsupported,
    };
}
