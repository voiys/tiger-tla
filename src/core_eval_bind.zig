//! Binder, set-iteration, record, and EXCEPT evaluation steps for `core_eval.zig`.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const StrId = intern.StrId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const invalid = core_ir.invalid_id;

pub const StepRes = union(enum) { cont, ret: ValueId, err: ErrKind };

pub const ErrKind = enum(u8) {
    trap_case,
    div_zero,
    bad_domain,
    bad_field,
    bad_type,
    no_next,
    choose_empty,
    overflow,
    other,
};

pub const EvalError = error{ OutOfMemory, MayErrorSoundnessViolation };

fn push_ir_kids(
    gpa: std.mem.Allocator,
    ir: *const core_ir.CoreIr,
    id: ExprId,
    target: SymId,
    stack: *std.ArrayList(ExprId),
) !void {
    switch (ir.tags[id]) {
        .op, .builtin_call, .op_call, .apply_expr, .fcn_apply => {
            if (ir.tags[id] == .apply_expr or ir.tags[id] == .fcn_apply) {
                try stack.append(gpa, ir.a[id]);
            }
            try stack.appendSlice(gpa, ir.ids_slice(ir.b[id], ir.c[id]));
        },
        .field_get, .tuple_proj => try stack.append(gpa, ir.a[id]),
        .if_expr => {
            try stack.append(gpa, ir.a[id]);
            try stack.append(gpa, ir.b[id]);
            try stack.append(gpa, ir.c[id]);
        },
        .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
            try stack.append(gpa, ir.b[id]);
            if (ir.a[id] != target) try stack.append(gpa, ir.c[id]);
        },
        .fcn_def => {
            const fd = ir.fcn_defs[ir.a[id]];
            try stack.append(gpa, fd.set_expr);
            if (fd.sym != target and fd.rec_sym != target) try stack.append(gpa, fd.body);
        },
        .record, .record_set => {
            for (ir.fields_slice(ir.a[id], ir.b[id])) |fd| try stack.append(gpa, fd.expr);
        },
        .except_one => {
            const es = ir.except_steps[ir.a[id]];
            try stack.append(gpa, es.base);
            if (!es.is_field) try stack.append(gpa, es.key_or_field);
            if (es.val_sym != target) try stack.append(gpa, es.val_expr);
        },
        .lambda => {
            for (ir.syms_slice(ir.a[id], ir.b[id])) |ps| {
                if (ps == target) return;
            }
            try stack.append(gpa, ir.c[id]);
        },
        .temporal_quant => {
            if (ir.a[id] != target) try stack.append(gpa, ir.b[id]);
        },
        else => {},
    }
}

pub fn sym_used_in(
    gpa: std.mem.Allocator,
    ir: *const core_ir.CoreIr,
    root: ExprId,
    target: SymId,
) bool {
    assert(root < ir.tags.len);
    assert(target < ir.syms.len);
    var stack: std.ArrayList(ExprId) = .empty;
    defer stack.deinit(gpa);
    stack.append(gpa, root) catch return true;
    while (stack.pop()) |id| {
        if (ir.tags[id] == .local_ref) {
            if (ir.a[id] == target) return true;
            continue;
        }
        push_ir_kids(gpa, ir, id, target, &stack) catch return true;
    }
    return false;
}

pub fn start_binder(m: anytype, f: anytype) EvalError!StepRes {
    const ir = &m.model.ir;
    const i: usize = f.expr;
    assert(i < ir.tags.len);
    assert(ir.tags.len == ir.meta.len);
    return switch (ir.tags[i]) {
        .quant_all, .quant_ex => m.push_pair(.quant_set, f.expr, f.env, ir.b[i], 0),
        .choose => m.push_pair(.choose_set, f.expr, f.env, ir.b[i], 0),
        .set_filter => m.push_pair(.filter_set, f.expr, f.env, ir.b[i], 0),
        .set_map => m.push_pair(.map_set, f.expr, f.env, ir.b[i], 0),
        .fcn_def => blk: {
            const fd = ir.fcn_defs[ir.a[i]];
            if (fd.rec_sym != invalid and sym_used_in(m.gpa, ir, fd.body, fd.rec_sym)) {
                break :blk .{ .err = .other };
            }
            break :blk m.push_pair(.fcn_set, f.expr, f.env, fd.set_expr, 0);
        },
        .record, .record_set => blk: {
            const fs = ir.fields_slice(ir.a[i], ir.b[i]);
            if (fs.len == 0) break :blk .{ .err = .other };
            try m.frames.append(m.gpa, .{
                .kind = .record_fields,
                .expr = f.expr,
                .env = f.env,
                .vbase = @intCast(m.vstack.items.len),
            });
            try m.push_eval(fs[0].expr, f.env);
            break :blk .cont;
        },
        .except_one => m.push_pair(
            .except_base,
            f.expr,
            f.env,
            ir.except_steps[ir.a[i]].base,
            0,
        ),
        else => .{ .err = .other },
    };
}

pub fn step_binder(m: anytype, f: anytype, v: ValueId) EvalError!StepRes {
    assert(f.expr < m.model.ir.tags.len);
    assert(v != value.none);
    return switch (f.kind) {
        .quant_set => start_set_iter(m, f, v, .quant_body),
        .choose_set => start_set_iter(m, f, v, .choose_body),
        .filter_set => start_set_iter(m, f, v, .filter_body),
        .map_set => start_set_iter(m, f, v, .map_body),
        .fcn_set => start_set_iter(m, f, v, .fcn_body),
        .quant_body, .choose_body, .filter_body, .map_body, .fcn_body => {
            return step_set_iter(m, f, v);
        },
        .record_fields => step_record_fields(m, f, v),
        .except_base => step_except_base(m, f, v),
        .except_key => step_except_key(m, f, v),
        .except_val => .{ .ret = m.pool.fcn_replace(f.a, f.b, v) catch |e|
            return m.map_err(e, .other) },
        else => .{ .err = .other },
    };
}

fn start_set_iter(
    m: anytype,
    f: anytype,
    set_v: ValueId,
    next_k: @TypeOf(f.kind),
) EvalError!StepRes {
    const ir = &m.model.ir;
    const p = m.pool;
    assert(p.consistent());
    assert(f.expr < ir.tags.len);
    if (!p.is_set(set_v)) return .{ .err = .bad_type };
    const el = p.elems(set_v) catch |e| return m.map_err(e, .bad_domain);
    const n = p.elem_count(el);
    if (n == 0) {
        return switch (next_k) {
            .quant_body => .{ .ret = p.mk_bool(ir.tags[f.expr] == .quant_all) },
            .choose_body => .{ .err = .choose_empty },
            .filter_body, .map_body => .{ .ret = p.empty_set },
            .fcn_body => .{ .ret = p.empty_tuple },
            else => .{ .err = .other },
        };
    }
    const sym = if (next_k == .fcn_body) ir.fcn_defs[ir.a[f.expr]].sym else ir.a[f.expr];
    const body = if (next_k == .fcn_body) ir.fcn_defs[ir.a[f.expr]].body else ir.c[f.expr];
    const nenv = try m.bind_env(f.env, sym, false, p.elem_at(el, 0), invalid, invalid);
    try m.frames.append(m.gpa, .{
        .kind = next_k,
        .expr = f.expr,
        .env = f.env,
        .a = el,
        .b = 0,
        .c = n,
        .vbase = @intCast(m.vstack.items.len),
    });
    try m.push_eval(body, nenv);
    return .cont;
}

fn step_set_iter(m: anytype, f: anytype, v: ValueId) EvalError!StepRes {
    const ir = &m.model.ir;
    const p = m.pool;
    assert(f.b < f.c);
    assert(f.expr < ir.tags.len);
    switch (f.kind) {
        .quant_body => {
            if (!ValuePool.is_bool(v)) return .{ .err = .bad_type };
            const is_all = ir.tags[f.expr] == .quant_all;
            if (p.bool_of(v) != is_all) return .{ .ret = v };
            if (f.b + 1 >= f.c) return .{ .ret = p.mk_bool(is_all) };
        },
        .choose_body => {
            if (!ValuePool.is_bool(v)) return .{ .err = .bad_type };
            if (p.bool_of(v)) return .{ .ret = p.elem_at(f.a, f.b) };
            if (f.b + 1 >= f.c) return .{ .err = .choose_empty };
        },
        .filter_body => {
            if (!ValuePool.is_bool(v)) {
                m.vstack.items.len = f.vbase;
                return .{ .err = .bad_type };
            }
            if (p.bool_of(v)) try m.vstack.append(m.gpa, p.elem_at(f.a, f.b));
        },
        .map_body, .fcn_body => try m.vstack.append(m.gpa, v),
        else => unreachable,
    }
    if (f.b + 1 < f.c) {
        const sym = if (f.kind == .fcn_body) ir.fcn_defs[ir.a[f.expr]].sym else ir.a[f.expr];
        const body = if (f.kind == .fcn_body) ir.fcn_defs[ir.a[f.expr]].body else ir.c[f.expr];
        const el = p.elem_at(f.a, f.b + 1);
        const nenv = try m.bind_env(f.env, sym, false, el, invalid, invalid);
        var nf = f;
        nf.b += 1;
        try m.frames.append(m.gpa, nf);
        try m.push_eval(body, nenv);
        return .cont;
    }
    defer m.vstack.items.len = f.vbase;
    const vals = m.vstack.items[f.vbase..];
    if (f.kind != .fcn_body) {
        return if (p.mk_set_raw(vals)) |s| .{ .ret = s } else |e| m.map_err(e, .other);
    }
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(m.gpa);
    var i: u32 = 0;
    while (i < f.c) : (i += 1) try keys.append(m.gpa, p.elem_at(f.a, i));
    return if (p.mk_fcn_pairs(keys.items, vals)) |fc|
        .{ .ret = fc }
    else |e|
        m.map_err(e, .other);
}

fn step_record_fields(m: anytype, f: anytype, v: ValueId) EvalError!StepRes {
    const ir = &m.model.ir;
    assert(f.expr < ir.tags.len);
    assert(v != value.none);
    const fs = ir.fields_slice(ir.a[f.expr], ir.b[f.expr]);
    try m.vstack.append(m.gpa, v);
    if (f.step + 1 < fs.len) {
        try m.push_next_arg(f, fs[f.step + 1].expr);
        return .cont;
    }
    defer m.vstack.items.len = f.vbase;
    var names: std.ArrayList(StrId) = .empty;
    defer names.deinit(m.gpa);
    for (fs) |fd| try names.append(m.gpa, fd.name);
    const vals = m.vstack.items[f.vbase..];
    const res = if (ir.tags[f.expr] == .record_set) blk: {
        @import("core_ir_const.zig").sort_fields_by_id(names.items, vals);
        break :blk m.pool.mk_rec_set(names.items, vals);
    } else m.pool.mk_record(names.items, vals);
    return if (res) |r| .{ .ret = r } else |e| m.map_err(e, .bad_type);
}

fn step_except_base(m: anytype, f: anytype, base_v: ValueId) EvalError!StepRes {
    assert(f.expr < m.model.ir.tags.len);
    assert(base_v != value.none);
    const es = m.model.ir.except_steps[m.model.ir.a[f.expr]];
    if (es.is_field) {
        if (m.pool.tag(base_v) != .record) return .{ .err = .bad_type };
        const kv = m.pool.mk_str(es.key_or_field) catch |e| return m.map_err(e, .other);
        var kf = f;
        kf.kind = .except_key;
        kf.a = base_v;
        return step_except_key(m, kf, kv);
    }
    return m.push_pair(.except_key, f.expr, f.env, es.key_or_field, base_v);
}

fn step_except_key(m: anytype, f: anytype, key_v: ValueId) EvalError!StepRes {
    assert(f.expr < m.model.ir.tags.len);
    assert(key_v != value.none);
    const es = m.model.ir.except_steps[m.model.ir.a[f.expr]];
    if (es.is_field and m.pool.tag(f.a) != .record) return .{ .err = .bad_type };
    if (!m.pool.is_fcn_like(f.a)) return .{ .err = .bad_type };
    const pos = (m.pool.fcn_find(f.a, key_v) catch |e|
        return m.map_err(e, .bad_type)) orelse return .{ .ret = f.a };
    const old_v = m.pool.fcn_apply(f.a, key_v) catch |e| {
        return if (e == error.OutOfMemory) error.OutOfMemory else .{ .ret = f.a };
    };
    const nenv = try m.bind_env(f.env, es.val_sym, false, old_v, invalid, invalid);
    try m.frames.append(m.gpa, .{
        .kind = .except_val,
        .expr = f.expr,
        .env = f.env,
        .a = f.a,
        .b = pos,
    });
    try m.push_eval(es.val_expr, nenv);
    return .cont;
}
